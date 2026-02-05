"""
Improved LUT Matching System
Matches LUTs based on color science, not scene analysis
"""

import sys
import io
import numpy as np
from pathlib import Path
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import euclidean
import json
import re

from lut_analyzer import CubeLUTParser, LUTApplicator


def safe_print(msg):
    """Print with Unicode error handling for Windows"""
    try:
        print(msg, flush=True)  # Flush to ensure output appears immediately
    except UnicodeEncodeError:
        # Replace problematic characters
        safe_msg = msg.encode('ascii', 'replace').decode('ascii')
        print(safe_msg, flush=True)


class PersonDetector:
    """Detect if an image contains a person using simple heuristics"""
    
    @staticmethod
    def detect_person(image_path, confidence_threshold=0.15):
        """
        Detect if an image likely contains a person
        Uses skin tone detection and region analysis
        
        Returns:
            tuple: (has_person: bool, confidence: float)
        """
        try:
            img = Image.open(image_path).convert('RGB')
            img_array = np.array(img) / 255.0
            
            # Skin tone detection based on RGB ranges
            # Typical skin tones in RGB: R > G > B, with specific ranges
            r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
            
            # Skin tone conditions (normalized 0-1)
            # More permissive to catch more skin tones
            # Basic skin tone: warm colors where R > B
            skin_mask_warm = (
                (r > 0.15) & (g > 0.1) & (b > 0.05) &  # Lower minimum thresholds
                (r > b) &  # Red more than blue (warmth indicator)
                (r - b > 0.02) &  # Even small red-blue difference
                (r < 0.98) & (g < 0.98) & (b < 0.98)  # Not too bright (avoid highlights)
            )
            
            # Also check for lighter skin tones that might have R ≈ G > B
            skin_mask_light = (
                (r > 0.5) & (g > 0.4) & (b > 0.3) &
                (r > b * 1.1) &  # R at least 10% more than B
                (g > b * 1.05)  # G slightly more than B
            )
            
            skin_mask = skin_mask_warm | skin_mask_light
            
            skin_pixel_ratio = np.mean(skin_mask)
            
            # Additional check: look for face-like regions (central, roughly circular)
            h, w = img_array.shape[:2]
            center_y, center_x = h // 2, w // 2
            
            # Check upper-center region (typical face position in portraits)
            upper_center_region = skin_mask[max(0, center_y - h//2):min(h, center_y + h//4),
                                           max(0, center_x - w//3):min(w, center_x + w//3)]
            upper_center_ratio = np.mean(upper_center_region) if upper_center_region.size > 0 else 0
            
            # Check full central region
            central_region = skin_mask[max(0, center_y - h//3):min(h, center_y + h//3),
                                      max(0, center_x - w//3):min(w, center_x + w//3)]
            central_skin_ratio = np.mean(central_region) if central_region.size > 0 else 0
            
            # Combined confidence - weight upper center more (face location)
            confidence = min(1.0, (skin_pixel_ratio * 1.5 + central_skin_ratio * 1.0 + upper_center_ratio * 2.0) / 3.0)
            
            # If ANY significant skin pixels are found, be cautious
            if skin_pixel_ratio > 0.03:  # More than 3% skin pixels
                confidence = max(confidence, 0.2)  # Ensure at least 20% confidence
            
            # PPE / full-body suit heuristic: person may have no visible skin (mask, suit, gloves).
            # In industrial/cleanroom shots, the person is often the only large non-gray region
            # (suit color: blue, green, etc.). Machinery is silver/white/gray.
            center_h, center_w = h // 2, w // 2
            y0, y1 = max(0, center_y - center_h//2), min(h, center_y + center_h//2)
            x0, x1 = max(0, center_x - center_w//2), min(w, center_x + center_w//2)
            center_crop = img_array[y0:y1, x0:x1, :]
            if center_crop.size > 0:
                r_c, g_c, b_c = center_crop[:,:,0], center_crop[:,:,1], center_crop[:,:,2]
                # Pixels that are "colored" (not neutral gray): saturation or channel spread
                channel_spread = np.maximum(np.maximum(r_c, g_c), b_c) - np.minimum(np.minimum(r_c, g_c), b_c)
                not_gray = channel_spread > 0.12  # has discernible color
                # Avoid bright white (highlights) and dark shadows
                mid_range = (np.mean(center_crop, axis=2) > 0.15) & (np.mean(center_crop, axis=2) < 0.92)
                colored_center_ratio = np.mean(not_gray & mid_range)
                if colored_center_ratio > 0.12:  # Significant colored region in center (e.g. suit)
                    confidence = max(confidence, 0.40)  # Treat as possible person (PPE / suit)
                    safe_print(f"   Center colored region (PPE/suit heuristic): {colored_center_ratio:.1%} -> boosting person confidence")
            
            has_person = confidence >= confidence_threshold
            
            safe_print(f"   Skin detection: {skin_pixel_ratio:.1%} skin pixels, confidence: {confidence:.1%}")
            
            return has_person, confidence
            
        except Exception as e:
            safe_print(f"   [!] Person detection error: {e}")
            return False, 0.0


class LUTNameAnalyzer:
    """Analyze LUT names and descriptions to determine if they're safe for portraits"""
    
    # Keywords that suggest a LUT is NOT suitable for portraits
    UNSAFE_FOR_PEOPLE_KEYWORDS = [
        'metal', 'object', 'dark clouds', 'dark', 'dramatic', 
        'cinematic', 'harsh', 'industrial', 'technical',
        'machinery', 'machine', 'equipment'
    ]
    
    # Keywords that suggest a LUT IS suitable for portraits
    SAFE_FOR_PEOPLE_KEYWORDS = [
        'portrait', 'people', 'person', 'skin', 'natural', 
        'soft', 'warm', 'indoor', 'outdoor', 'sunlight',
        'greenery', 'bright', 'cool', 'lighting'
    ]
    
    @staticmethod
    def is_unsafe_for_people(lut_name):
        """
        Check if a LUT name suggests it's unsafe for portraits
        
        Args:
            lut_name: Name of the LUT file (e.g., "special scenario – metal object.CUBE")
            
        Returns:
            tuple: (is_unsafe: bool, penalty_score: float)
        """
        name_lower = lut_name.lower()
        
        # Check for unsafe keywords
        unsafe_matches = [kw for kw in LUTNameAnalyzer.UNSAFE_FOR_PEOPLE_KEYWORDS 
                         if kw in name_lower]
        
        # Check for safe keywords (can offset unsafe ones)
        safe_matches = [kw for kw in LUTNameAnalyzer.SAFE_FOR_PEOPLE_KEYWORDS 
                       if kw in name_lower]
        
        # Calculate penalty (0 = no penalty, higher = more penalty)
        if unsafe_matches:
            # Base penalty for unsafe keywords
            penalty = len(unsafe_matches) * 0.5
            
            # Reduce penalty if safe keywords also present
            if safe_matches:
                penalty = max(0, penalty - len(safe_matches) * 0.2)
            
            return True, penalty
        
        return False, 0.0


class ColorStateAnalyzer:
    """Analyze the current color state of an image"""
    
    @staticmethod
    def analyze_color_state(image_path):
        """
        Analyze image's current color characteristics
        Returns a feature vector describing what's wrong/right with colors
        """
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img) / 255.0
        
        features = []
        
        # 1. Overall color balance (should be neutral)
        r_mean, g_mean, b_mean = np.mean(img_array, axis=(0, 1))
        
        # Color cast indicators (deviation from neutral gray)
        features.append(r_mean - 0.5)  # Red bias
        features.append(g_mean - 0.5)  # Green bias
        features.append(b_mean - 0.5)  # Blue bias
        
        # 2. Temperature (red vs blue)
        temperature = r_mean - b_mean
        features.append(temperature)
        
        # 3. Tint (green vs magenta)
        tint = g_mean - (r_mean + b_mean) / 2
        features.append(tint)
        
        # 4. Exposure analysis
        luminance = 0.299 * img_array[:,:,0] + 0.587 * img_array[:,:,1] + 0.114 * img_array[:,:,2]
        mean_luminance = np.mean(luminance)
        features.append(mean_luminance - 0.5)  # Exposure deviation from ideal
        
        # 5. Contrast (std of luminance)
        contrast = np.std(luminance)
        features.append(contrast - 0.15)  # Deviation from ideal contrast
        
        # 6. Histogram analysis - are pixels well distributed?
        # Check if we have good shadow, midtone, highlight distribution
        shadows = np.mean(luminance < 0.33)
        midtones = np.mean((luminance >= 0.33) & (luminance < 0.66))
        highlights = np.mean(luminance >= 0.66)
        
        # Ideal is roughly 1/3 each
        features.append(shadows - 0.33)
        features.append(midtones - 0.33)
        features.append(highlights - 0.33)
        
        # 7. Color saturation
        # For each pixel, how far are the channels from each other?
        pixel_saturation = np.std(img_array, axis=2)
        mean_saturation = np.mean(pixel_saturation)
        features.append(mean_saturation - 0.1)  # Deviation from ideal saturation
        
        # 8. Clipping detection (over/underexposed pixels)
        clipped_low = np.mean(luminance < 0.05)
        clipped_high = np.mean(luminance > 0.95)
        features.append(clipped_low)
        features.append(clipped_high)
        
        return np.array(features)


class LUTTransformationAnalyzer:
    """Analyze what transformation each LUT provides"""
    
    @staticmethod
    def analyze_lut_transformation(lut_path):
        """
        Analyze what transformation a LUT provides
        Returns a feature vector describing what the LUT does
        """
        lut_array, lut_size = CubeLUTParser.parse_cube_file(lut_path)
        
        # Create identity LUT for comparison
        identity = LUTTransformationAnalyzer.create_identity_lut(lut_size)
        
        # Calculate the transformation (what changes does this LUT make?)
        delta = lut_array - identity
        
        features = []
        
        # 1. Color balance changes
        # How much does it shift each channel overall?
        features.append(np.mean(delta[:,:,:,0]))  # R shift
        features.append(np.mean(delta[:,:,:,1]))  # G shift
        features.append(np.mean(delta[:,:,:,2]))  # B shift
        
        # 2. Temperature shift (R vs B)
        temp_shift = np.mean(delta[:,:,:,0]) - np.mean(delta[:,:,:,2])
        features.append(temp_shift)
        
        # 3. Tint shift (G vs RB)
        tint_shift = np.mean(delta[:,:,:,1]) - (np.mean(delta[:,:,:,0]) + np.mean(delta[:,:,:,2])) / 2
        features.append(tint_shift)
        
        # 4. Exposure/brightness shift
        luminance_shift = 0.299 * np.mean(delta[:,:,:,0]) + 0.587 * np.mean(delta[:,:,:,1]) + 0.114 * np.mean(delta[:,:,:,2])
        features.append(luminance_shift)
        
        # 5. Contrast change (how much does it stretch/compress the range?)
        output_range = np.std(lut_array)
        input_range = np.std(identity)
        contrast_change = output_range - input_range
        features.append(contrast_change)
        
        # 6. Shadow adjustment (what does it do to dark values?)
        shadow_region = lut_size // 3
        shadow_delta = delta[:shadow_region, :shadow_region, :shadow_region, :]
        shadow_lift = np.mean(shadow_delta)
        features.append(shadow_lift)
        
        # 7. Midtone adjustment
        mid_start = lut_size // 3
        mid_end = 2 * lut_size // 3
        mid_delta = delta[mid_start:mid_end, mid_start:mid_end, mid_start:mid_end, :]
        mid_adjustment = np.mean(mid_delta)
        features.append(mid_adjustment)
        
        # 8. Highlight adjustment
        high_start = 2 * lut_size // 3
        high_delta = delta[high_start:, high_start:, high_start:, :]
        high_adjustment = np.mean(high_delta)
        features.append(high_adjustment)
        
        # 9. Saturation change
        # Check if it makes colors more or less saturated
        # For neutral points, see if they stay neutral or get colored
        neutral_indices = [
            (lut_size//4, lut_size//4, lut_size//4),
            (lut_size//2, lut_size//2, lut_size//2),
            (3*lut_size//4, 3*lut_size//4, 3*lut_size//4),
        ]
        saturation_change = 0
        for idx in neutral_indices:
            color = lut_array[idx]
            saturation_change += np.std(color)
        features.append(saturation_change / len(neutral_indices))
        
        # 10. How aggressive is the transformation?
        transformation_magnitude = np.mean(np.abs(delta))
        features.append(transformation_magnitude)
        
        return np.array(features)
    
    @staticmethod
    def create_identity_lut(size):
        """Create an identity LUT (no transformation)"""
        coords = np.linspace(0, 1, size)
        r, g, b = np.meshgrid(coords, coords, coords, indexing='ij')
        return np.stack([r, g, b], axis=-1)


class SmartLUTMatcher:
    """Match LUTs based on what the image needs, not what it shows"""
    
    def __init__(self):
        self.lut_transformations = {}
        self.lut_paths = {}
        self.pca = None
        self.scaler = StandardScaler()
        self.lut_pca_coords = {}
        
    def train(self, luts_dir):
        """
        Analyze all LUTs to understand what transformations they provide
        """
        safe_print("[*] Analyzing LUT transformations...")
        
        luts_path = Path(luts_dir)
        all_features = []
        lut_names = []
        
        for lut_file in luts_path.glob("*.CUBE"):
            safe_print(f"   Analyzing LUT: {lut_file.name[:50]}...")
            
            features = LUTTransformationAnalyzer.analyze_lut_transformation(lut_file)
            
            self.lut_transformations[lut_file.name] = features
            self.lut_paths[lut_file.name] = lut_file
            all_features.append(features)
            lut_names.append(lut_file.name)
        
        # Build PCA model of transformations
        features_matrix = np.array(all_features)
        
        safe_print(f"\n[*] Building PCA model from {len(lut_names)} LUTs...")
        features_scaled = self.scaler.fit_transform(features_matrix)
        
        self.pca = PCA(n_components=2)
        pca_coords = self.pca.fit_transform(features_scaled)
        
        safe_print(f"[+] PCA explained variance: {sum(self.pca.explained_variance_ratio_):.2%}")
        
        # Store PCA coordinates for each LUT
        for i, lut_name in enumerate(lut_names):
            self.lut_pca_coords[lut_name] = pca_coords[i]
        
        safe_print("[+] LUT matcher trained successfully!\n")
        
        return lut_names, pca_coords
    
    def find_best_lut(self, image_path):
        """
        Find the best LUT for an image based on what correction it needs
        """
        safe_print(f"[*] Analyzing image: {image_path}")
        
        # Check if image contains a person
        has_person, person_confidence = PersonDetector.detect_person(image_path)
        if has_person:
            safe_print(f"   [+] Person detected (confidence: {person_confidence:.2%})")
            safe_print(f"   [+] Applying name-based filtering for portrait safety")
        
        # Analyze what's wrong with the current image
        image_state = ColorStateAnalyzer.analyze_color_state(image_path)
        
        safe_print(f"   Image color state analyzed")
        safe_print(f"   Temperature bias: {image_state[3]:.3f}")
        safe_print(f"   Tint bias: {image_state[4]:.3f}")
        safe_print(f"   Exposure deviation: {image_state[5]:.3f}")
        safe_print(f"   Contrast deviation: {image_state[6]:.3f}")
        
        # Find which LUT provides the OPPOSITE transformation
        # (to bring the image back to neutral/ideal)
        
        # Simple approach: find LUT that would correct these issues
        best_lut = None
        best_score = float('inf')
        
        for lut_name, lut_transform in self.lut_transformations.items():
            # Score: how well does this LUT correct the image's issues?
            
            # We want LUT transformations that are OPPOSITE to image deviations
            # Temperature: if image is too warm (high), we want cold LUT (negative transform)
            temp_correction = abs(image_state[3] + lut_transform[3])  # Should sum to ~0
            tint_correction = abs(image_state[4] + lut_transform[4])
            exposure_correction = abs(image_state[5] + lut_transform[5])
            contrast_correction = abs(image_state[6] + lut_transform[6])
            
            # Combined score (lower is better)
            score = (
                temp_correction * 2.0 +      # Weight temperature highly
                tint_correction * 2.0 +       # Weight tint highly  
                exposure_correction * 1.5 +   # Exposure is important
                contrast_correction * 1.0      # Contrast less critical
            )
            
            # Apply name-based penalty if person is detected
            if has_person:
                is_unsafe, penalty = LUTNameAnalyzer.is_unsafe_for_people(lut_name)
                if is_unsafe:
                    # Apply penalty: multiply score (makes it worse)
                    # Higher penalty for higher confidence person detection
                    penalty_multiplier = 1.0 + (penalty * person_confidence * 2.0)
                    score = score * penalty_multiplier
                    safe_print(f"   [!] Penalizing LUT (unsafe for portraits, penalty: {penalty:.2f})")
            
            if score < best_score:
                best_score = score
                best_lut = lut_name
        
        # Get PCA coordinates for visualization
        lut_pca = self.lut_pca_coords[best_lut]
        
        # Calculate confidence (inverse of score)
        confidence = 1 / (1 + best_score)
        
        # Near-neutral check: don't over-correct images that are already well balanced
        # (e.g. cleanroom, studio) - apply LUT at reduced strength
        temp_dev = abs(image_state[3])
        tint_dev = abs(image_state[4])
        exp_dev = abs(image_state[5])
        contrast_dev = abs(image_state[6])
        deviation_magnitude = temp_dev + tint_dev + 0.8 * exp_dev + 0.5 * contrast_dev
        if deviation_magnitude < 0.15:
            recommended_strength = 0.25
            safe_print(f"   [~] Image already near neutral (deviation: {deviation_magnitude:.3f}) -> recommend LUT strength: {recommended_strength:.0%}")
        elif deviation_magnitude < 0.25:
            recommended_strength = 0.55
            safe_print(f"   [~] Image slightly off (deviation: {deviation_magnitude:.3f}) -> recommend LUT strength: {recommended_strength:.0%}")
        else:
            recommended_strength = 1.0
        
        safe_print(f"\n   [+] Best LUT selected")
        safe_print(f"   [+] Correction score: {best_score:.4f}")
        safe_print(f"   [+] Confidence: {confidence:.2%}")
        safe_print(f"   [+] PCA coordinates: ({lut_pca[0]:.2f}, {lut_pca[1]:.2f})\n")
        
        return {
            'recommended_lut': best_lut,
            'lut_path': self.lut_paths[best_lut],
            'confidence': confidence,
            'correction_score': best_score,
            'pca_coords': lut_pca.tolist(),
            'person_detected': has_person,
            'person_confidence': person_confidence,
            'recommended_strength': recommended_strength,
            'color_deviation_magnitude': float(deviation_magnitude),
        }
    
    def apply_best_lut(self, image_path, output_path):
        """Find and apply the best LUT to an image"""
        result = self.find_best_lut(image_path)
        
        print(f"[*] Applying LUT: {result['recommended_lut']}")
        LUTApplicator.apply_lut_to_image(
            image_path,
            result['lut_path'],
            output_path
        )
        print(f"[+] Graded image saved to: {output_path}\n")
        
        return result


def main():
    """Test the improved LUT matcher"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python lut_matcher.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Initialize matcher
    matcher = SmartLUTMatcher()
    
    # Train on existing LUTs
    luts_dir = Path("../Frontend/public/luts")
    if not luts_dir.exists():
        print("[-] Error: public/luts directory not found!")
        sys.exit(1)
    
    matcher.train(luts_dir)
    
    # Find and apply best LUT
    output_path = Path(image_path).stem + "_corrected" + Path(image_path).suffix
    result = matcher.apply_best_lut(image_path, output_path)
    
    # Save metadata
    metadata_path = Path(image_path).stem + "_correction.json"
    with open(metadata_path, 'w') as f:
        json.dump({
            'input_image': image_path,
            'recommended_lut': result['recommended_lut'],
            'confidence': result['confidence'],
            'correction_score': result['correction_score'],
            'pca_coordinates': result['pca_coords'],
            'output_image': output_path
        }, f, indent=2)
    
    print(f"[+] Metadata saved to: {metadata_path}")
    print("[+] COMPLETE!")


if __name__ == "__main__":
    main()



