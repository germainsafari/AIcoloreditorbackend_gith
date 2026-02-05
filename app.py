"""
FastAPI for LUT Analysis and Auto-Grading
Provides REST endpoints for the web interface
"""

import sys
import io

# Force UTF-8 encoding for Windows console FIRST (before any prints)
if sys.platform == 'win32':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except:
        pass

import base64
from pathlib import Path
import tempfile
import os
import urllib.parse
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from lut_analyzer import LUTApplicator, CubeLUTParser
from lut_matcher import SmartLUTMatcher
from PIL import Image, ImageFilter
import numpy as np


def safe_print(msg):
    """Print with Unicode error handling for Windows"""
    try:
        print(msg, flush=True)  # Flush to ensure output appears immediately
    except UnicodeEncodeError:
        print(msg.encode('ascii', 'replace').decode('ascii'), flush=True)


def safe_header_value(value):
    """Make a string safe for HTTP headers (ASCII only)"""
    if isinstance(value, str):
        # URL-encode non-ASCII characters
        return urllib.parse.quote(value, safe=' .-_')
    return str(value)


# Try to import rembg for person segmentation
try:
    from rembg import remove, new_session
    REMBG_AVAILABLE = True
    print("[+] rembg loaded - person segmentation available", flush=True)
except ImportError as e:
    REMBG_AVAILABLE = False
    print(f"[!] rembg not available - person segmentation disabled: {e}", flush=True)
except Exception as e:
    REMBG_AVAILABLE = False
    print(f"[!] rembg error: {e}", flush=True)

app = FastAPI(title="LUT Auto-Grading API")

# Enable CORS for web frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-LUT-Used", "X-Confidence", "X-Person-Preserved", "X-Person-Confidence", "X-Protection-Method", "X-Correction-Score"],  # Expose custom headers to browser
)

# Global matcher instance (trained once on startup)
matcher = None

# Configuration
UPLOAD_FOLDER = tempfile.gettempdir()
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

# LUT families mapping
FAMILY_MAPPING = {
    "Neutralize Warm": [
        "Industry - Metals 3-Large.CUBE",
        "Industry - Metals 3-Large 2.CUBE"
    ],
    "Neutralize Cold": [
        "Industry - Battery solutions 1-Large.CUBE",
        "Industry - Battery solutions 1-Large 2.CUBE"
    ],
    "Fix Exposure High": [
        "MOLM Helsinki Factory Product Painting - 3-Large.CUBE"
    ],
    "Fix Exposure Low": [
        "Laptop, review and businessman with client collaboration, teamwork and strategy for company finance.CUBE"
    ],
    "People / HR / R&D": [
        "ABB EB ANNA HR 6.CUBE",
        "ABB EB CLAIRE R&D 10-1.CUBE",
        "MOIM Vaasa Plant Photoshoot - 6.CUBE",
        "GettyImages_615332840.CUBE"
    ],
    "Industrial / Technical": [
        "ABB EB TOBIAS HYDROPOWER 12-Large.CUBE",
        "Electrification Key Visual - Innovation-Large.CUBE",
        "SWIFTI CRB 1300 - 2-Large.CUBE",
        "MOLM Västerås Factory Manufacturing - 17-Large_2.CUBE",
        "Solar powered agricultural robot industriously operating in the field.CUBE",
        "Solar powered agricultural robot industriously operating in the field 2.CUBE"
    ]
}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def init_matcher():
    """Initialize and train the LUT matcher on startup"""
    global matcher
    
    try:
        safe_print("[*] Initializing LUT matcher...")
        
        # Get the directory where this script is located (more reliable than cwd)
        script_dir = Path(__file__).parent.resolve()
        safe_print(f"   Script directory: {script_dir}")
        safe_print(f"   Current working directory: {Path.cwd()}")
        
        # List what's in the script directory for debugging
        try:
            contents = list(script_dir.iterdir())
            safe_print(f"   Script dir contents: {[c.name for c in contents[:20]]}")
        except Exception as e:
            safe_print(f"   Could not list script dir: {e}")
        
        matcher = SmartLUTMatcher()
        
        # Try multiple paths for LUTs - use absolute paths based on script location
        paths_to_try = [
            script_dir / "luts",                    # Same folder as app.py
            Path("/app/luts"),                       # Docker absolute path
            Path("luts"),                            # Relative to cwd
            Path("public/luts"),
            Path("../Frontend/public/luts"),
            Path("../Frontend/dist/luts"),
        ]
        
        luts_dir = None
        for path in paths_to_try:
            abs_path = path.resolve() if not path.is_absolute() else path
            exists = path.exists()
            safe_print(f"   Checking path: {abs_path} - exists: {exists}")
            if exists:
                luts_dir = path
                break
        
        if luts_dir is None:
            safe_print("[!] Warning: LUTs directory not found. API will return errors.")
            safe_print("[!] Checked all paths but none exist. Make sure 'luts' folder is deployed.")
            return
        
        safe_print(f"   Using LUTs directory: {luts_dir.resolve()}")
        
        # List LUT files
        lut_files = list(luts_dir.glob("*.CUBE"))
        safe_print(f"   Found {len(lut_files)} LUT files")
        
        if len(lut_files) == 0:
            safe_print("[!] Warning: No .CUBE files found in luts directory!")
            # List what IS in the directory
            try:
                all_files = list(luts_dir.iterdir())
                safe_print(f"   Directory contains: {[f.name for f in all_files[:10]]}")
            except Exception as e:
                safe_print(f"   Could not list directory: {e}")
            return
        
        matcher.train(luts_dir)
        safe_print(f"[+] Matcher ready! Loaded {len(matcher.lut_paths)} LUTs")
        
    except Exception as e:
        safe_print(f"[-] Error in init_matcher: {e}")
        import traceback
        safe_print(traceback.format_exc())
        matcher = None


@app.on_event("startup")
async def startup_event():
    """Initialize matcher on startup"""
    import sys
    from datetime import datetime
    
    # Force flush stdout/stderr to ensure logs appear
    print(f"\n===== Application Startup at {datetime.now().isoformat()} =====", flush=True)
    print(f"Python version: {sys.version}", flush=True)
    print(f"Platform: {sys.platform}", flush=True)
    
    try:
        init_matcher()
    except Exception as e:
        print(f"[!!!] CRITICAL ERROR during startup: {e}", flush=True)
        import traceback
        print(traceback.format_exc(), flush=True)
    
    print("===== Startup Complete =====\n", flush=True)


@app.get("/")
def greet_json():
    """Root endpoint"""
    return {"Hello": "World!", "service": "LUT Auto-Grading API"}


@app.get("/api/health")
def health_check():
    """Health check endpoint with detailed status"""
    return {
        'status': 'ok',
        'classifier_ready': matcher is not None,
        'rembg_available': REMBG_AVAILABLE,
        'luts_loaded': len(matcher.lut_paths) if matcher else 0
    }


@app.get("/api/debug")
def debug_info():
    """Debug endpoint to diagnose deployment issues"""
    import sys
    
    script_dir = Path(__file__).parent.resolve()
    cwd = Path.cwd()
    
    # Check various paths for luts
    paths_to_check = [
        script_dir / "luts",
        Path("/app/luts"),
        Path("luts"),
        cwd / "luts",
    ]
    
    path_info = {}
    for p in paths_to_check:
        try:
            exists = p.exists()
            contents = []
            if exists and p.is_dir():
                contents = [f.name for f in list(p.iterdir())[:20]]
            path_info[str(p.resolve() if not p.is_absolute() else p)] = {
                'exists': exists,
                'contents': contents
            }
        except Exception as e:
            path_info[str(p)] = {'error': str(e)}
    
    # List script directory contents
    script_dir_contents = []
    try:
        script_dir_contents = [f.name for f in script_dir.iterdir()]
    except Exception as e:
        script_dir_contents = [f"Error: {e}"]
    
    return {
        'python_version': sys.version,
        'platform': sys.platform,
        'script_dir': str(script_dir),
        'cwd': str(cwd),
        'script_dir_contents': script_dir_contents,
        'path_checks': path_info,
        'matcher_ready': matcher is not None,
        'luts_loaded': len(matcher.lut_paths) if matcher else 0,
        'lut_names': list(matcher.lut_paths.keys()) if matcher else []
    }


@app.post("/api/analyze")
async def analyze_image(image: UploadFile = File(...)):
    """
    Analyze an uploaded image and return the best matching LUT
    
    Returns JSON with:
    - recommended_lut: Best LUT filename
    - confidence: Confidence score (0-1)
    - pca_coords: [x, y] coordinates in PCA space
    - correction_score: How well this LUT corrects the image
    """
    if matcher is None:
        raise HTTPException(status_code=500, detail='Matcher not initialized')
    
    if not image.filename:
        raise HTTPException(status_code=400, detail='No image selected')
    
    if not allowed_file(image.filename):
        raise HTTPException(status_code=400, detail='Invalid file type')
    
    try:
        # Save uploaded file temporarily
        filename = image.filename
        temp_path = os.path.join(UPLOAD_FOLDER, filename)
        
        with open(temp_path, "wb") as f:
            content = await image.read()
            f.write(content)
        
        # Find best matching LUT
        result = matcher.find_best_lut(temp_path)
        
        # Clean up
        os.remove(temp_path)
        
        # Determine family from the LUT name (for backward compatibility)
        lut_name = result['recommended_lut']
        family = "Auto-Corrected"
        for family_name, luts in FAMILY_MAPPING.items():
            if lut_name in luts:
                family = family_name
                break
        
        return {
            'success': True,
            'family': family,
            'recommended_lut': result['recommended_lut'],
            'confidence': result['confidence'],
            'pca_coords': result['pca_coords'],
            'correction_score': result['correction_score']
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze-and-grade")
async def analyze_and_grade(image: UploadFile = File(...)):
    """
    Analyze an image and apply the best matching LUT, returning the graded image
    
    Returns the graded image file
    """
    if matcher is None:
        raise HTTPException(status_code=500, detail='Matcher not initialized')
    
    if not image.filename:
        raise HTTPException(status_code=400, detail='No image selected')
    
    if not allowed_file(image.filename):
        raise HTTPException(status_code=400, detail='Invalid file type')
    
    try:
        # Save uploaded file temporarily
        filename = image.filename
        temp_input = os.path.join(UPLOAD_FOLDER, f"input_{filename}")
        temp_output = os.path.join(UPLOAD_FOLDER, f"graded_{filename}")
        
        with open(temp_input, "wb") as f:
            content = await image.read()
            f.write(content)
        
        # Find best LUT and apply it
        result = matcher.apply_best_lut(temp_input, temp_output)
        
        # Return the graded image
        return FileResponse(
            temp_output,
            media_type='image/jpeg',
            filename=f"graded_{filename}",
            headers={
                'X-LUT-Used': result['recommended_lut'],
                'X-Confidence': str(result['confidence']),
                'X-Correction-Score': str(result['correction_score'])
            }
        )
    
    except Exception as e:
        # Clean up on error
        try:
            if os.path.exists(temp_input):
                os.remove(temp_input)
            if os.path.exists(temp_output):
                os.remove(temp_output)
        except:
            pass
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/families")
def get_families():
    """Get list of all LUT families and their LUTs"""
    return {
        'families': FAMILY_MAPPING
    }


@app.get("/api/pca-data")
def get_pca_data():
    """Get PCA coordinates for all LUTs (for visualization)"""
    if matcher is None:
        raise HTTPException(status_code=500, detail='Matcher not initialized')
    
    data = {
        'luts': {
            name: coords.tolist() 
            for name, coords in matcher.lut_pca_coords.items()
        },
        'explained_variance': matcher.pca.explained_variance_ratio_.tolist()
    }
    
    return data


# Person segmentation session (cached for performance)
rembg_session = None

def get_rembg_session():
    """Get or create rembg session"""
    global rembg_session
    if rembg_session is None and REMBG_AVAILABLE:
        safe_print("[*] Initializing rembg session (this may take a moment on first use)...")
        try:
            # Use isnet-general-use which is good for human segmentation
            # Other options: u2net, u2netp, u2net_human_seg, silueta, isnet-general-use
            rembg_session = new_session("isnet-general-use")
            safe_print("[+] rembg session ready")
        except Exception as e:
            safe_print(f"[!] Failed to create rembg session: {e}")
            # Try default session
            try:
                rembg_session = new_session()
                safe_print("[+] rembg session ready (default model)")
            except Exception as e2:
                safe_print(f"[!] Failed to create default rembg session: {e2}")
                return None
    return rembg_session


def create_person_mask(image: Image.Image, blur_radius: int = 15) -> Image.Image:
    """
    Create a person mask from an image using rembg
    Returns a grayscale mask where white = person, black = background
    """
    if not REMBG_AVAILABLE:
        safe_print("   [!] rembg not available for mask creation")
        return None
    
    try:
        session = get_rembg_session()
        if session is None:
            safe_print("   [!] Could not get rembg session")
            return None
        
        safe_print("   Calling rembg remove()...")
        
        # Remove background - this returns the mask
        result = remove(image, session=session, only_mask=True)
        
        # Result is already a mask (grayscale)
        mask = result.convert('L')
        
        safe_print(f"   Mask created: {mask.size}, mode: {mask.mode}")
        
        # Apply blur for smooth edges
        if blur_radius > 0:
            # Apply multiple blur passes for very smooth edges
            mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius // 2))
            safe_print(f"   Blur applied: {blur_radius}px")
        
        return mask
    except Exception as e:
        safe_print(f"   [!] Error creating mask: {e}")
        import traceback
        safe_print(traceback.format_exc())
        return None


def apply_lut_with_mask(image: Image.Image, lut_path: str, mask: Image.Image) -> Image.Image:
    """
    Apply LUT to image while preserving masked areas (people)
    
    Args:
        image: Original image
        lut_path: Path to .CUBE LUT file
        mask: Grayscale mask where white = preserve original, black = apply LUT
        
    Returns:
        Composited image with LUT applied to background only
    """
    # Load and parse LUT
    lut_array, lut_size = CubeLUTParser.parse_cube_file(lut_path)
    
    # Convert image to numpy array
    img_array = np.array(image.convert('RGB')) / 255.0
    
    # Apply LUT to entire image
    graded_array = LUTApplicator.apply_lut_3d(img_array, lut_array, lut_size)
    graded_array = (np.clip(graded_array, 0, 1) * 255).astype(np.uint8)
    graded_image = Image.fromarray(graded_array)
    
    # Convert mask to same size as image
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.Resampling.LANCZOS)
    
    # Ensure mask is grayscale
    mask = mask.convert('L')
    
    # Composite: use mask to blend original (for people) with graded (for background)
    # mask white = original, mask black = graded
    result = Image.composite(image.convert('RGB'), graded_image, mask)
    
    return result


@app.post("/api/segment-person")
async def segment_person(image: UploadFile = File(...)):
    """
    Segment person from image and return the mask as base64 PNG
    
    Returns JSON with:
    - success: bool
    - has_person: bool
    - mask: base64 encoded PNG of the mask (white = person)
    """
    if not REMBG_AVAILABLE:
        raise HTTPException(status_code=503, detail='Person segmentation not available')
    
    if not image.filename:
        raise HTTPException(status_code=400, detail='No image provided')
    
    try:
        # Read image
        content = await image.read()
        img = Image.open(io.BytesIO(content)).convert('RGB')
        
        print(f"[*] Segmenting person from {image.filename} ({img.size[0]}x{img.size[1]})")
        
        # Create mask
        mask = create_person_mask(img, blur_radius=20)
        
        if mask is None:
            return {
                'success': False,
                'has_person': False,
                'error': 'Segmentation failed'
            }
        
        # Check if any person was detected (mask has significant white areas)
        mask_array = np.array(mask)
        person_coverage = np.mean(mask_array > 128) * 100
        has_person = person_coverage > 1.0  # At least 1% of image is person
        
        print(f"   Person coverage: {person_coverage:.1f}%")
        
        # Convert mask to base64 PNG
        mask_buffer = io.BytesIO()
        mask.save(mask_buffer, format='PNG', optimize=True)
        mask_base64 = base64.b64encode(mask_buffer.getvalue()).decode('utf-8')
        
        return {
            'success': True,
            'has_person': has_person,
            'person_coverage': person_coverage,
            'mask': mask_base64,
            'width': img.size[0],
            'height': img.size[1]
        }
        
    except Exception as e:
        print(f"[-] Segmentation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/apply-lut-with-mask")
async def apply_lut_with_mask_endpoint(
    image: UploadFile = File(...),
    lut_name: str = Form(...),
    preserve_people: bool = Form(True)
):
    """
    Apply a LUT to an image while preserving people's skin tones
    
    Args:
        image: The image file
        lut_name: Name of the .CUBE LUT file to apply
        preserve_people: If True, detect and preserve people in the image
        
    Returns:
        The graded image as JPEG
    """
    if not image.filename:
        raise HTTPException(status_code=400, detail='No image provided')
    
    try:
        # Read image
        content = await image.read()
        img = Image.open(io.BytesIO(content)).convert('RGB')
        original_size = img.size
        
        print(f"[*] Processing {image.filename} with LUT: {lut_name}")
        print(f"   Image size: {original_size[0]}x{original_size[1]}")
        
        # Find LUT file - use absolute paths based on script location
        script_dir = Path(__file__).parent.resolve()
        lut_path = None
        for luts_dir in [script_dir / "luts", Path("/app/luts"), Path("luts"), Path("public/luts"), Path("../Frontend/public/luts")]:
            potential_path = luts_dir / lut_name
            if potential_path.exists():
                lut_path = potential_path
                break
        
        if lut_path is None:
            raise HTTPException(status_code=404, detail=f'LUT not found: {lut_name}')
        
        # Create person mask if requested
        mask = None
        if preserve_people and REMBG_AVAILABLE:
            print("   Creating person mask...")
            mask = create_person_mask(img, blur_radius=25)
            
            if mask:
                # Check if any person detected
                mask_array = np.array(mask)
                person_coverage = np.mean(mask_array > 128) * 100
                print(f"   Person coverage: {person_coverage:.1f}%")
                
                if person_coverage < 1.0:
                    print("   No significant person detected, applying LUT to full image")
                    mask = None
        
        # Apply LUT (with or without mask)
        if mask:
            print("   Applying LUT with person preservation...")
            result = apply_lut_with_mask(img, str(lut_path), mask)
        else:
            print("   Applying LUT to full image...")
            img_array = np.array(img) / 255.0
            lut_array, lut_size = CubeLUTParser.parse_cube_file(str(lut_path))
            graded_array = LUTApplicator.apply_lut_3d(img_array, lut_array, lut_size)
            graded_array = (np.clip(graded_array, 0, 1) * 255).astype(np.uint8)
            result = Image.fromarray(graded_array)
        
        # Ensure output is same size as input
        if result.size != original_size:
            result = result.resize(original_size, Image.Resampling.LANCZOS)
        
        # Convert to JPEG with high quality
        output_buffer = io.BytesIO()
        result.save(output_buffer, format='JPEG', quality=95, optimize=True)
        output_buffer.seek(0)
        
        print(f"   Done! Output size: {len(output_buffer.getvalue())} bytes")
        
        return Response(
            content=output_buffer.getvalue(),
            media_type='image/jpeg',
            headers={
                'X-Person-Preserved': 'true' if mask else 'false',
                'X-LUT-Applied': lut_name
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"[-] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def blend_images(original: Image.Image, graded: Image.Image, strength: float) -> Image.Image:
    """
    Blend original and graded images with given strength.
    strength=1.0 means full graded, strength=0.0 means full original
    """
    orig_array = np.array(original).astype(float)
    grad_array = np.array(graded).astype(float)
    blended = orig_array * (1 - strength) + grad_array * strength
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


@app.post("/api/analyze-and-grade-with-mask")
async def analyze_and_grade_with_mask(
    image: UploadFile = File(...),
    preserve_people: bool = Form(True)
):
    """
    Analyze an image, find the best LUT, and apply it while preserving people
    
    This is the main endpoint that combines:
    1. Image analysis
    2. LUT selection
    3. Person segmentation
    4. Masked LUT application
    
    Returns the graded image as JPEG with headers containing analysis info
    """
    if matcher is None:
        raise HTTPException(status_code=500, detail='Matcher not initialized')
    
    if not image.filename:
        raise HTTPException(status_code=400, detail='No image provided')
    
    temp_path = None
    try:
        # Save image temporarily for analysis
        content = await image.read()
        temp_path = os.path.join(UPLOAD_FOLDER, f"temp_{image.filename}")
        
        with open(temp_path, "wb") as f:
            f.write(content)
        
        # Analyze image and find best LUT
        safe_print(f"[*] Analyzing {image.filename}...")
        result = matcher.find_best_lut(temp_path)
        
        # Load image for processing
        img = Image.open(temp_path).convert('RGB')
        original_size = img.size
        
        lut_name = result['recommended_lut']
        person_detected = result.get('person_detected', False)
        person_confidence = result.get('person_confidence', 0.0)
        
        safe_print(f"   Best LUT: {lut_name}")
        safe_print(f"   Confidence: {result['confidence']:.2%}")
        safe_print(f"   Person detected by matcher: {person_detected} ({person_confidence:.1%})")
        safe_print(f"   rembg available: {REMBG_AVAILABLE}")
        
        # Get LUT path
        lut_path = result['lut_path']
        
        # Create person mask if requested and rembg is available
        mask = None
        person_preserved = False
        
        if preserve_people and REMBG_AVAILABLE:
            safe_print("   Creating person mask with rembg...")
            try:
                mask = create_person_mask(img, blur_radius=30)  # Increased blur for smoother edges
                
                if mask:
                    mask_array = np.array(mask)
                    person_coverage = np.mean(mask_array > 128) * 100
                    safe_print(f"   Person coverage from mask: {person_coverage:.1f}%")
                    
                    if person_coverage >= 0.5:  # Lower threshold - even small person areas should be preserved
                        person_preserved = True
                    else:
                        safe_print("   Person coverage too low, mask discarded")
                        mask = None
                else:
                    safe_print("   Mask creation returned None")
            except Exception as e:
                safe_print(f"   [!] Mask creation failed: {e}")
                mask = None
        elif preserve_people and not REMBG_AVAILABLE:
            safe_print("   [!] Person masking requested but rembg not available")
        
        # Apply LUT based on what we can do
        protection_method = "none"  # Track how we protected the person
        
        if mask and person_preserved:
            # Best case: we have a mask, apply LUT only to background
            safe_print("   Applying LUT with person preservation (masked)...")
            graded = apply_lut_with_mask(img, str(lut_path), mask)
            protection_method = "masked"
        elif person_detected and preserve_people and not person_preserved:
            # Person detected but no mask available
            # Lower threshold to 0.3 (30%) - be more careful with any detected person
            if person_confidence > 0.3:
                # Significant person confidence - skip LUT entirely to protect skin
                safe_print(f"   [!] Person detected ({person_confidence:.1%}) but no mask - SKIPPING LUT to protect skin")
                graded = img  # Return original image
                person_preserved = True  # Mark as preserved (by skipping)
                protection_method = "skipped"
            else:
                # Very low confidence - apply weak LUT
                safe_print(f"   [!] Low person confidence ({person_confidence:.1%}) - applying MINIMAL correction (20%)...")
                img_array = np.array(img) / 255.0
                lut_array, lut_size = CubeLUTParser.parse_cube_file(str(lut_path))
                graded_array = LUTApplicator.apply_lut_3d(img_array, lut_array, lut_size)
                graded_array = (np.clip(graded_array, 0, 1) * 255).astype(np.uint8)
                full_graded = Image.fromarray(graded_array)
                # Blend with only 20% LUT strength to preserve skin tones
                graded = blend_images(img, full_graded, strength=0.20)
                person_preserved = True  # We ARE trying to preserve the person
                protection_method = "minimal"
                safe_print("   Applied at 20% strength to preserve skin tones")
        else:
            # No person detected or preservation not requested - apply LUT (possibly at reduced strength)
            strength = result.get('recommended_strength', 1.0)
            img_array = np.array(img) / 255.0
            lut_array, lut_size = CubeLUTParser.parse_cube_file(str(lut_path))
            graded_array = LUTApplicator.apply_lut_3d(img_array, lut_array, lut_size)
            graded_array = (np.clip(graded_array, 0, 1) * 255).astype(np.uint8)
            full_graded = Image.fromarray(graded_array)
            if strength >= 0.99:
                safe_print("   Applying full LUT to image (no person detected)...")
                graded = full_graded
            else:
                safe_print(f"   Applying LUT at {strength:.0%} strength (image near neutral or low correction needed)...")
                graded = blend_images(img, full_graded, strength=strength)
        
        safe_print(f"   Protection method: {protection_method}")
        
        # Ensure output is same size as input
        if graded.size != original_size:
            graded = graded.resize(original_size, Image.Resampling.LANCZOS)
        
        # Clean up temp file
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        
        # Convert to JPEG
        output_buffer = io.BytesIO()
        graded.save(output_buffer, format='JPEG', quality=95, optimize=True)
        output_buffer.seek(0)
        
        safe_print(f"   Done! Person preserved: {person_preserved}, method: {protection_method}")
        
        # Use safe header values (ASCII only for HTTP headers)
        return Response(
            content=output_buffer.getvalue(),
            media_type='image/jpeg',
            headers={
                'X-LUT-Used': safe_header_value(lut_name),
                'X-Confidence': str(result['confidence']),
                'X-Person-Preserved': 'true' if person_preserved else 'false',
                'X-Person-Confidence': str(round(person_confidence, 3)),
                'X-Protection-Method': protection_method,
                'X-Correction-Score': str(result['correction_score']),
                'X-LUT-Strength': str(round(result.get('recommended_strength', 1.0), 2)),
                'X-Color-Deviation': str(round(result.get('color_deviation_magnitude', 0), 3))
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"[-] Error: {e}")
        # Clean up on error
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except:
            pass
        raise HTTPException(status_code=500, detail=str(e))

