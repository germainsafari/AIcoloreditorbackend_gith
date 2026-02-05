"""
LUT Analyzer and Auto-Grading System
This script analyzes an input image, generates its color profile,
projects it into PCA space, finds the closest LUT family, and applies
the best matching LUT automatically.
"""

import numpy as np
import re
from pathlib import Path
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import euclidean
import json
import sys


class CubeLUTParser:
    """Parse .CUBE LUT files"""
    
    @staticmethod
    def parse_cube_file(filepath):
        """Parse a .CUBE file and return its 3D LUT data"""
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
        
        lut_size = None
        lut_data = []
        
        for line in lines:
            line = line.strip()
            
            # Skip comments and empty lines
            if not line or line.startswith('#'):
                continue
            
            # Get LUT size
            if line.startswith('LUT_3D_SIZE'):
                lut_size = int(line.split()[-1])
                continue
            
            # Skip title and domain lines
            if line.startswith('TITLE') or line.startswith('DOMAIN_MIN') or line.startswith('DOMAIN_MAX'):
                continue
            
            # Parse RGB values
            parts = line.split()
            if len(parts) == 3:
                try:
                    r, g, b = map(float, parts)
                    lut_data.append([r, g, b])
                except ValueError:
                    continue
        
        if lut_size is None:
            # Estimate size from data length
            lut_size = round(len(lut_data) ** (1/3))
        
        lut_array = np.array(lut_data).reshape((lut_size, lut_size, lut_size, 3))
        return lut_array, lut_size


class LUTFeatureExtractor:
    """Extract features from LUT files for PCA analysis"""
    
    @staticmethod
    def extract_features(lut_array):
        """
        Extract comprehensive features from a LUT 3D array
        Returns a feature vector describing the LUT's color transformation
        """
        features = []
        
        # 1. Mean color shift for each channel
        lut_size = lut_array.shape[0]
        identity_lut = LUTFeatureExtractor.create_identity_lut(lut_size)
        color_shift = lut_array - identity_lut
        
        features.extend([
            np.mean(color_shift[:,:,:,0]),  # Mean R shift
            np.mean(color_shift[:,:,:,1]),  # Mean G shift
            np.mean(color_shift[:,:,:,2]),  # Mean B shift
        ])
        
        # 2. Standard deviation of color shifts
        features.extend([
            np.std(color_shift[:,:,:,0]),
            np.std(color_shift[:,:,:,1]),
            np.std(color_shift[:,:,:,2]),
        ])
        
        # 3. Color shift for specific regions (shadows, midtones, highlights)
        # Shadows (0-33%)
        shadow_idx = lut_size // 3
        shadow_shift = color_shift[:shadow_idx, :shadow_idx, :shadow_idx, :]
        features.extend([
            np.mean(shadow_shift[:,:,:,0]),
            np.mean(shadow_shift[:,:,:,1]),
            np.mean(shadow_shift[:,:,:,2]),
        ])
        
        # Midtones (33-66%)
        mid_start = lut_size // 3
        mid_end = 2 * lut_size // 3
        mid_shift = color_shift[mid_start:mid_end, mid_start:mid_end, mid_start:mid_end, :]
        features.extend([
            np.mean(mid_shift[:,:,:,0]),
            np.mean(mid_shift[:,:,:,1]),
            np.mean(mid_shift[:,:,:,2]),
        ])
        
        # Highlights (66-100%)
        high_start = 2 * lut_size // 3
        high_shift = color_shift[high_start:, high_start:, high_start:, :]
        features.extend([
            np.mean(high_shift[:,:,:,0]),
            np.mean(high_shift[:,:,:,1]),
            np.mean(high_shift[:,:,:,2]),
        ])
        
        # 4. Contrast changes (difference between highlights and shadows)
        highlights = lut_array[high_start:, high_start:, high_start:, :]
        shadows = lut_array[:shadow_idx, :shadow_idx, :shadow_idx, :]
        contrast = np.mean(highlights, axis=(0,1,2)) - np.mean(shadows, axis=(0,1,2))
        features.extend(contrast.tolist())
        
        # 5. Saturation changes
        # Sample some neutral colors and see how they're shifted
        neutral_indices = [
            (0, 0, 0),  # Black
            (lut_size//2, lut_size//2, lut_size//2),  # Gray
            (lut_size-1, lut_size-1, lut_size-1),  # White
        ]
        
        for idx in neutral_indices:
            color = lut_array[idx]
            # Check if neutral colors stay neutral or get colored
            color_deviation = np.std(color)
            features.append(color_deviation)
        
        # 6. Temperature (red-blue balance)
        red_mean = np.mean(lut_array[:,:,:,0])
        blue_mean = np.mean(lut_array[:,:,:,2])
        temperature = red_mean - blue_mean
        features.append(temperature)
        
        # 7. Tint (green-magenta balance)
        green_mean = np.mean(lut_array[:,:,:,1])
        red_blue_mean = (red_mean + blue_mean) / 2
        tint = green_mean - red_blue_mean
        features.append(tint)
        
        # 8. Overall luminance shift
        luminance_shift = np.mean(color_shift)
        features.append(luminance_shift)
        
        # 9. Variance in each channel (how much modification)
        features.extend([
            np.var(lut_array[:,:,:,0]),
            np.var(lut_array[:,:,:,1]),
            np.var(lut_array[:,:,:,2]),
        ])
        
        return np.array(features)
    
    @staticmethod
    def create_identity_lut(size):
        """Create an identity LUT (no color transformation)"""
        coords = np.linspace(0, 1, size)
        r, g, b = np.meshgrid(coords, coords, coords, indexing='ij')
        return np.stack([r, g, b], axis=-1)


class ImageAnalyzer:
    """Analyze images and extract color characteristics"""
    
    @staticmethod
    def analyze_image(image_path):
        """
        Analyze an image and return features that can be compared
        to LUT features
        """
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img) / 255.0  # Normalize to 0-1
        
        features = []
        
        # 1. Mean color values
        features.extend([
            np.mean(img_array[:,:,0]),
            np.mean(img_array[:,:,1]),
            np.mean(img_array[:,:,2]),
        ])
        
        # 2. Color standard deviations
        features.extend([
            np.std(img_array[:,:,0]),
            np.std(img_array[:,:,1]),
            np.std(img_array[:,:,2]),
        ])
        
        # 3. Analyze shadows, midtones, highlights
        luminance = 0.299 * img_array[:,:,0] + 0.587 * img_array[:,:,1] + 0.114 * img_array[:,:,2]
        
        # Shadows (luminance < 0.33)
        shadow_mask = luminance < 0.33
        if np.any(shadow_mask):
            shadow_pixels = img_array[shadow_mask]
            features.extend([
                np.mean(shadow_pixels[:,0]),
                np.mean(shadow_pixels[:,1]),
                np.mean(shadow_pixels[:,2]),
            ])
        else:
            features.extend([0, 0, 0])
        
        # Midtones (0.33 <= luminance < 0.66)
        mid_mask = (luminance >= 0.33) & (luminance < 0.66)
        if np.any(mid_mask):
            mid_pixels = img_array[mid_mask]
            features.extend([
                np.mean(mid_pixels[:,0]),
                np.mean(mid_pixels[:,1]),
                np.mean(mid_pixels[:,2]),
            ])
        else:
            features.extend([0.5, 0.5, 0.5])
        
        # Highlights (luminance >= 0.66)
        high_mask = luminance >= 0.66
        if np.any(high_mask):
            high_pixels = img_array[high_mask]
            features.extend([
                np.mean(high_pixels[:,0]),
                np.mean(high_pixels[:,1]),
                np.mean(high_pixels[:,2]),
            ])
        else:
            features.extend([1, 1, 1])
        
        # 4. Contrast (difference between highlights and shadows)
        if np.any(high_mask) and np.any(shadow_mask):
            contrast = np.mean(img_array[high_mask], axis=0) - np.mean(img_array[shadow_mask], axis=0)
            features.extend(contrast.tolist())
        else:
            features.extend([0, 0, 0])
        
        # 5. Color cast detection
        # Check if grays are actually neutral
        gray_mask = (np.abs(img_array[:,:,0] - img_array[:,:,1]) < 0.1) & \
                    (np.abs(img_array[:,:,1] - img_array[:,:,2]) < 0.1)
        if np.any(gray_mask):
            gray_pixels = img_array[gray_mask]
            gray_deviation = np.std(gray_pixels, axis=1)
            features.extend([
                np.mean(gray_deviation),
                np.std(gray_deviation),
                len(gray_pixels) / (img_array.shape[0] * img_array.shape[1])
            ])
        else:
            features.extend([0, 0, 0])
        
        # 6. Temperature (red-blue balance)
        temperature = np.mean(img_array[:,:,0]) - np.mean(img_array[:,:,2])
        features.append(temperature)
        
        # 7. Tint (green-magenta balance)
        tint = np.mean(img_array[:,:,1]) - (np.mean(img_array[:,:,0]) + np.mean(img_array[:,:,2])) / 2
        features.append(tint)
        
        # 8. Overall brightness
        features.append(np.mean(luminance))
        
        # 9. Variance in each channel
        features.extend([
            np.var(img_array[:,:,0]),
            np.var(img_array[:,:,1]),
            np.var(img_array[:,:,2]),
        ])
        
        return np.array(features)


class LUTFamilyClassifier:
    """Classify images into LUT families using PCA"""
    
    def __init__(self):
        self.pca = None
        self.scaler = StandardScaler()
        self.lut_features = {}
        self.lut_pca_coords = {}
        self.families = {}
        self.family_centroids = {}
    
    def train_on_existing_luts(self, luts_dir, family_mapping):
        """
        Train PCA model on existing LUT files
        
        Args:
            luts_dir: Path to directory containing .CUBE files
            family_mapping: Dictionary mapping family names to list of LUT filenames
        """
        print("[*] Analyzing existing LUTs...")
        
        # Store family mapping
        self.families = family_mapping
        
        # Extract features from all LUTs
        all_features = []
        lut_names = []
        
        luts_path = Path(luts_dir)
        
        for family_name, lut_files in family_mapping.items():
            for lut_file in lut_files:
                lut_path = luts_path / lut_file
                if not lut_path.exists():
                    try:
                        print(f"[!] Warning: {lut_file} not found, skipping...")
                    except UnicodeEncodeError:
                        print(f"[!] Warning: LUT file not found, skipping...")
                    continue
                
                try:
                    print(f"   Analyzing {lut_file}...")
                except UnicodeEncodeError:
                    print(f"   Analyzing LUT file...")
                lut_array, lut_size = CubeLUTParser.parse_cube_file(lut_path)
                features = LUTFeatureExtractor.extract_features(lut_array)
                
                self.lut_features[lut_file] = features
                all_features.append(features)
                lut_names.append((lut_file, family_name))
        
        # Convert to array
        features_matrix = np.array(all_features)
        
        # Standardize features
        print("\n[*] Standardizing features...")
        features_scaled = self.scaler.fit_transform(features_matrix)
        
        # Apply PCA
        print("[*] Computing PCA...")
        self.pca = PCA(n_components=2)  # 2D for visualization compatibility
        pca_coords = self.pca.fit_transform(features_scaled)
        
        print(f"[+] PCA explained variance: {sum(self.pca.explained_variance_ratio_):.2%}")
        
        # Store PCA coordinates for each LUT
        for i, (lut_name, family_name) in enumerate(lut_names):
            self.lut_pca_coords[lut_name] = {
                'coords': pca_coords[i],
                'family': family_name
            }
        
        # Calculate family centroids
        print("\n[*] Computing family centroids...")
        for family_name in family_mapping.keys():
            family_coords = [
                data['coords'] for lut_name, data in self.lut_pca_coords.items()
                if data['family'] == family_name
            ]
            if family_coords:
                self.family_centroids[family_name] = np.mean(family_coords, axis=0)
                try:
                    print(f"   {family_name}: {len(family_coords)} LUTs")
                except (UnicodeEncodeError, UnicodeDecodeError):
                    print(f"   Family: {len(family_coords)} LUTs")
        
        print("\n[+] PCA model trained successfully!\n")
    
    def classify_image(self, image_path):
        """
        Analyze an image and classify it into a LUT family
        
        Returns:
            dict with 'family', 'pca_coords', 'recommended_lut', and 'confidence'
        """
        if self.pca is None:
            raise ValueError("PCA model not trained. Call train_on_existing_luts first.")
        
        print(f"[*] Analyzing image: {image_path}")
        
        # Extract features from image
        image_features = ImageAnalyzer.analyze_image(image_path)
        
        # Standardize and project into PCA space
        image_features_scaled = self.scaler.transform([image_features])
        pca_coords = self.pca.transform(image_features_scaled)[0]
        
        print(f"   PCA coordinates: ({pca_coords[0]:.2f}, {pca_coords[1]:.2f})")
        
        # Find closest family (by centroid)
        min_distance = float('inf')
        closest_family = None
        
        for family_name, centroid in self.family_centroids.items():
            distance = euclidean(pca_coords, centroid)
            if distance < min_distance:
                min_distance = distance
                closest_family = family_name
        
        # Find the specific LUT in that family closest to the image
        family_luts = [
            (lut_name, data['coords']) 
            for lut_name, data in self.lut_pca_coords.items()
            if data['family'] == closest_family
        ]
        
        min_lut_distance = float('inf')
        recommended_lut = None
        
        for lut_name, lut_coords in family_luts:
            distance = euclidean(pca_coords, lut_coords)
            if distance < min_lut_distance:
                min_lut_distance = distance
                recommended_lut = lut_name
        
        # Calculate confidence (inverse of distance, normalized)
        confidence = 1 / (1 + min_lut_distance)
        
        print(f"   [+] Closest family: {closest_family}")
        print(f"   [+] Recommended LUT: {recommended_lut}")
        print(f"   [+] Confidence: {confidence:.2%}\n")
        
        return {
            'family': closest_family,
            'pca_coords': pca_coords.tolist(),
            'recommended_lut': recommended_lut,
            'confidence': confidence,
            'distance_to_family': min_distance
        }


class LUTApplicator:
    """Apply a .CUBE LUT to an image"""
    
    @staticmethod
    def apply_lut_to_image(image_path, lut_path, output_path):
        """
        Apply a .CUBE LUT to an image and save the result
        """
        print(f"[*] Applying LUT to image...")
        
        # Load image
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img) / 255.0  # Normalize to 0-1
        
        # Load LUT
        lut_array, lut_size = CubeLUTParser.parse_cube_file(lut_path)
        
        # Apply LUT using trilinear interpolation
        result = LUTApplicator.apply_lut_3d(img_array, lut_array, lut_size)
        
        # Convert back to 8-bit and save
        result_8bit = (np.clip(result, 0, 1) * 255).astype(np.uint8)
        result_img = Image.fromarray(result_8bit)
        result_img.save(output_path)
        
        print(f"[+] Graded image saved to: {output_path}\n")
    
    @staticmethod
    def apply_lut_3d(image, lut, lut_size):
        """
        Apply 3D LUT to image using trilinear interpolation
        """
        h, w, c = image.shape
        result = np.zeros_like(image)
        
        # Scale RGB values to LUT indices
        r_idx = image[:,:,0] * (lut_size - 1)
        g_idx = image[:,:,1] * (lut_size - 1)
        b_idx = image[:,:,2] * (lut_size - 1)
        
        # Get integer parts (lower indices)
        r0 = np.floor(r_idx).astype(int)
        g0 = np.floor(g_idx).astype(int)
        b0 = np.floor(b_idx).astype(int)
        
        # Get upper indices
        r1 = np.minimum(r0 + 1, lut_size - 1)
        g1 = np.minimum(g0 + 1, lut_size - 1)
        b1 = np.minimum(b0 + 1, lut_size - 1)
        
        # Get fractional parts
        r_frac = (r_idx - r0).reshape(h, w, 1)
        g_frac = (g_idx - g0).reshape(h, w, 1)
        b_frac = (b_idx - b0).reshape(h, w, 1)
        
        # Trilinear interpolation
        c000 = lut[r0, g0, b0]
        c001 = lut[r0, g0, b1]
        c010 = lut[r0, g1, b0]
        c011 = lut[r0, g1, b1]
        c100 = lut[r1, g0, b0]
        c101 = lut[r1, g0, b1]
        c110 = lut[r1, g1, b0]
        c111 = lut[r1, g1, b1]
        
        c00 = c000 * (1 - b_frac) + c001 * b_frac
        c01 = c010 * (1 - b_frac) + c011 * b_frac
        c10 = c100 * (1 - b_frac) + c101 * b_frac
        c11 = c110 * (1 - b_frac) + c111 * b_frac
        
        c0 = c00 * (1 - g_frac) + c01 * g_frac
        c1 = c10 * (1 - g_frac) + c11 * g_frac
        
        result = c0 * (1 - r_frac) + c1 * r_frac
        
        return result


def main():
    """Main entry point for the LUT analysis and grading system"""
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python lut_analyzer.py <image_path>")
        print("\nExample:")
        print("  python lut_analyzer.py input.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"[-] Error: Image file '{image_path}' not found!")
        sys.exit(1)
    
    # Define LUT families (from main.js)
    family_mapping = {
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
    
    # Initialize classifier
    classifier = LUTFamilyClassifier()
    
    # Train on existing LUTs
    luts_dir = Path("../Frontend/public/luts")
    if not luts_dir.exists():
        print("[-] Error: 'public/luts' directory not found!")
        sys.exit(1)
    
    classifier.train_on_existing_luts(luts_dir, family_mapping)
    
    # Classify the input image
    result = classifier.classify_image(image_path)
    
    # Display results
    print("=" * 60)
    print("[*] ANALYSIS RESULTS")
    print("=" * 60)
    print(f"Input Image:       {image_path}")
    print(f"Detected Family:   {result['family']}")
    print(f"Recommended LUT:   {result['recommended_lut']}")
    print(f"Confidence:        {result['confidence']:.1%}")
    print(f"PCA Coordinates:   ({result['pca_coords'][0]:.2f}, {result['pca_coords'][1]:.2f})")
    print("=" * 60)
    
    # Apply the recommended LUT
    recommended_lut_path = luts_dir / result['recommended_lut']
    output_path = Path(image_path).stem + "_graded" + Path(image_path).suffix
    
    LUTApplicator.apply_lut_to_image(image_path, recommended_lut_path, output_path)
    
    print("[+] COMPLETE!")
    print(f"   Final graded image: {output_path}")
    
    # Save metadata
    metadata = {
        'input_image': image_path,
        'detected_family': result['family'],
        'recommended_lut': result['recommended_lut'],
        'confidence': result['confidence'],
        'pca_coordinates': result['pca_coords'],
        'output_image': output_path
    }
    
    metadata_path = Path(image_path).stem + "_analysis.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"   Analysis metadata: {metadata_path}")


if __name__ == "__main__":
    main()

