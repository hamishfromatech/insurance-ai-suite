'''
Damage Assessment & Estimation
Local computer vision tool to assess vehicle/property damage from images
'''

import os
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


class DamageAssessor:
    """Computer vision-based damage assessment system."""

    # Damage types and their severity levels
    DAMAGE_TYPES = {
        'vehicle': ['scratch', 'dent', 'crack', 'broken_glass', 'collision', 'rust'],
        'property': ['crack', 'water_damage', 'fire_damage', 'structural', 'roof_damage', 'mold']
    }

    # Severity levels
    SEVERITY_LEVELS = ['none', 'minor', 'moderate', 'severe', 'total_loss']

    # Repair cost estimates (base values, adjust by severity)
    REPAIR_COSTS = {
        'vehicle': {
            'scratch': {'minor': 200, 'moderate': 500, 'severe': 1500},
            'dent': {'minor': 150, 'moderate': 400, 'severe': 1000},
            'crack': {'minor': 300, 'moderate': 800, 'severe': 2000},
            'broken_glass': {'minor': 200, 'moderate': 500, 'severe': 1200},
            'collision': {'minor': 1000, 'moderate': 5000, 'severe': 15000},
            'rust': {'minor': 100, 'moderate': 500, 'severe': 2000}
        },
        'property': {
            'crack': {'minor': 500, 'moderate': 2000, 'severe': 8000},
            'water_damage': {'minor': 1000, 'moderate': 5000, 'severe': 20000},
            'fire_damage': {'minor': 2000, 'moderate': 10000, 'severe': 50000},
            'structural': {'minor': 2000, 'moderate': 10000, 'severe': 50000},
            'roof_damage': {'minor': 500, 'moderate': 3000, 'severe': 15000},
            'mold': {'minor': 500, 'moderate': 2000, 'severe': 10000}
        }
    }

    def __init__(self, model_path: str = None, damage_type: str = 'vehicle'):
        """
        Initialize damage assessor.

        Args:
            model_path: Path to ONNX model (optional)
            damage_type: 'vehicle' or 'property'
        """
        self.damage_type = damage_type
        self.onnx_session = None

        if model_path and HAS_ONNX:
            self.load_model(model_path)

    def load_model(self, path: str):
        """Load ONNX model for damage detection."""
        if HAS_ONNX:
            self.onnx_session = ort.InferenceSession(path)
            print(f"✓ ONNX model loaded: {path}")

    def assess_image(self, image_path: str) -> Dict:
        """
        Assess damage from an image.

        Args:
            image_path: Path to damage image

        Returns:
            Assessment results dictionary
        """
        if not os.path.exists(image_path):
            return {"error": f"Image not found: {image_path}"}

        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return {"error": f"Could not read image: {image_path}"}

        # Preprocess
        processed = self._preprocess_image(image)

        # Detect damage regions
        damage_regions = self._detect_damage_regions(processed)

        # Classify damage
        damage_classification = self._classify_damage(image, damage_regions)

        # Estimate severity
        severity = self._estimate_severity(damage_regions, damage_classification)

        # Calculate repair estimate
        repair_estimate = self._calculate_repair_estimate(
            damage_classification,
            severity
        )

        return {
            "source": image_path,
            "timestamp": datetime.now().isoformat(),
            "damage_type": self.damage_type,
            "damage_regions": damage_regions,
            "classification": damage_classification,
            "severity": severity,
            "repair_estimate": repair_estimate,
            "confidence": self._calculate_confidence(damage_regions)
        }

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for analysis."""
        # Resize for consistent processing
        max_dim = 1024
        h, w = image.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            image = cv2.resize(image, (int(w * scale), int(h * scale)))

        # Convert to different color spaces
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Apply Gaussian blur for noise reduction
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)

        return {
            'original': image,
            'gray': gray,
            'hsv': hsv,
            'blurred': blurred,
            'edges': edges
        }

    def _detect_damage_regions(self, processed: Dict) -> List[Dict]:
        """Detect potential damage regions in image."""
        regions = []

        # Find contours
        contours, _ = cv2.findContours(
            processed['edges'],
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Filter contours by size
        min_area = 500
        max_area = processed['original'].shape[0] * processed['original'].shape[1] * 0.5

        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                x, y, w, h = cv2.boundingRect(contour)

                # Calculate region properties
                roi = processed['original'][y:y+h, x:x+w]
                gray_roi = processed['gray'][y:y+h, x:x+w]

                # Color variance (damage often has different color)
                color_variance = np.std(roi)

                # Texture analysis
                texture = self._analyze_texture(gray_roi)

                regions.append({
                    'bbox': [int(x), int(y), int(w), int(h)],
                    'area': float(area),
                    'color_variance': float(color_variance),
                    'texture_score': texture,
                    'aspect_ratio': float(w / h) if h > 0 else 0
                })

        return regions

    def _analyze_texture(self, gray_roi: np.ndarray) -> float:
        """Analyze texture of a region."""
        if gray_roi.size == 0:
            return 0.0

        # Laplacian variance as texture measure
        laplacian = cv2.Laplacian(gray_roi, cv2.CV_64F)
        return float(laplacian.var())

    def _classify_damage(self, image: np.ndarray, regions: List[Dict]) -> Dict:
        """Classify type of damage."""
        classification = {
            'detected_types': [],
            'primary_damage': None,
            'confidence_scores': {}
        }

        if self.onnx_session:
            # Use ONNX model for classification
            input_img = self._prepare_model_input(image)
            input_name = self.onnx_session.get_inputs()[0].name
            outputs = self.onnx_session.run(None, {input_name: input_img})

            # Parse model output
            scores = outputs[0][0]
            damage_types = self.DAMAGE_TYPES[self.damage_type]

            for i, score in enumerate(scores):
                if i < len(damage_types):
                    classification['confidence_scores'][damage_types[i]] = float(score)
                    if score > 0.5:
                        classification['detected_types'].append(damage_types[i])

            if classification['detected_types']:
                classification['primary_damage'] = max(
                    classification['detected_types'],
                    key=lambda x: classification['confidence_scores'].get(x, 0)
                )
        else:
            # Rule-based classification
            classification = self._rule_based_classification(image, regions)

        return classification

    def _rule_based_classification(self, image: np.ndarray, regions: List[Dict]) -> Dict:
        """Rule-based damage classification when no model available."""
        classification = {
            'detected_types': [],
            'primary_damage': None,
            'confidence_scores': {}
        }

        if not regions:
            classification['primary_damage'] = 'none'
            return classification

        # Analyze color patterns
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Check for rust (orange/brown)
        rust_mask = cv2.inRange(hsv, np.array([10, 100, 100]), np.array([30, 255, 255]))
        rust_ratio = np.sum(rust_mask > 0) / rust_mask.size

        # Check for cracks (high edge density)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = np.sum(edges > 0) / edges.size

        # Check for broken glass (irregular patterns)
        # Simplified: high texture variance
        texture_scores = [r['texture_score'] for r in regions]
        avg_texture = np.mean(texture_scores) if texture_scores else 0

        # Assign scores
        damage_types = self.DAMAGE_TYPES[self.damage_type]

        for dtype in damage_types:
            score = 0.0

            if dtype == 'rust':
                score = min(rust_ratio * 10, 1.0)
            elif dtype == 'crack':
                score = min(edge_ratio * 5, 1.0)
            elif dtype == 'scratch':
                score = min(edge_ratio * 3, 1.0) if avg_texture < 100 else 0.3
            elif dtype == 'dent':
                score = 0.5 if len(regions) > 2 and avg_texture < 50 else 0.2
            elif dtype == 'collision':
                score = min(len(regions) / 10, 1.0) if len(regions) > 5 else 0.1

            classification['confidence_scores'][dtype] = score
            if score > 0.3:
                classification['detected_types'].append(dtype)

        if classification['detected_types']:
            classification['primary_damage'] = max(
                classification['detected_types'],
                key=lambda x: classification['confidence_scores'].get(x, 0)
            )
        else:
            classification['primary_damage'] = 'unknown'

        return classification

    def _estimate_severity(self, regions: List[Dict], classification: Dict) -> str:
        """Estimate damage severity."""
        if not regions:
            return 'none'

        # Calculate total damaged area
        total_area = sum(r['area'] for r in regions)

        # Get average texture score
        avg_texture = np.mean([r['texture_score'] for r in regions]) if regions else 0

        # Get number of distinct damage regions
        num_regions = len(regions)

        # Severity scoring
        severity_score = 0

        # Area factor
        if total_area > 50000:
            severity_score += 3
        elif total_area > 20000:
            severity_score += 2
        elif total_area > 5000:
            severity_score += 1

        # Region count factor
        if num_regions > 5:
            severity_score += 2
        elif num_regions > 2:
            severity_score += 1

        # Texture factor
        if avg_texture > 500:
            severity_score += 1

        # Map to severity level
        if severity_score >= 5:
            return 'severe'
        elif severity_score >= 3:
            return 'moderate'
        elif severity_score >= 1:
            return 'minor'
        else:
            return 'none'

    def _calculate_repair_estimate(self, classification: Dict, severity: str) -> Dict:
        """Calculate repair cost estimate."""
        estimate = {
            'low': 0,
            'mid': 0,
            'high': 0,
            'currency': 'USD'
        }

        if severity == 'none':
            return estimate

        primary_damage = classification.get('primary_damage', 'unknown')
        costs = self.REPAIR_COSTS.get(self.damage_type, {})

        if primary_damage in costs:
            severity_costs = costs[primary_damage].get(severity, 0)

            # Estimate range
            estimate['low'] = int(severity_costs * 0.8)
            estimate['mid'] = int(severity_costs)
            estimate['high'] = int(severity_costs * 1.5)
        else:
            # Default estimate based on severity
            base_costs = {'minor': 500, 'moderate': 2000, 'severe': 10000}
            base = base_costs.get(severity, 0)
            estimate['low'] = int(base * 0.8)
            estimate['mid'] = int(base)
            estimate['high'] = int(base * 1.5)

        return estimate

    def _calculate_confidence(self, regions: List[Dict]) -> float:
        """Calculate confidence score for assessment."""
        if not regions:
            return 0.0

        # Base confidence on number of regions and their properties
        confidence = min(len(regions) / 5, 1.0) * 0.5

        # Add confidence from region quality
        if regions:
            avg_area = np.mean([r['area'] for r in regions])
            confidence += min(avg_area / 10000, 0.5)

        return round(min(confidence, 1.0), 2)

    def _prepare_model_input(self, image: np.ndarray) -> np.ndarray:
        """Prepare image for ONNX model input."""
        # Resize to model input size (typically 224x224 or 300x300)
        input_size = 224
        resized = cv2.resize(image, (input_size, input_size))

        # Normalize
        normalized = resized.astype(np.float32) / 255.0

        # Add batch dimension
        return np.expand_dims(normalized, 0)

    def compare_images(self, before_path: str, after_path: str) -> Dict:
        """
        Compare before and after images for damage assessment.

        Args:
            before_path: Path to before image
            after_path: Path to after image

        Returns:
            Comparison results
        """
        before_result = self.assess_image(before_path)
        after_result = self.assess_image(after_path)

        comparison = {
            "timestamp": datetime.now().isoformat(),
            "before": before_result,
            "after": after_result,
            "changes": {}
        }

        # Calculate changes
        if 'error' not in before_result and 'error' not in after_result:
            before_regions = len(before_result.get('damage_regions', []))
            after_regions = len(after_result.get('damage_regions', []))

            comparison['changes'] = {
                'new_damage_regions': max(0, after_regions - before_regions),
                'severity_change': self._compare_severity(
                    before_result.get('severity', 'none'),
                    after_result.get('severity', 'none')
                ),
                'estimated_new_damage_cost': max(
                    0,
                    after_result.get('repair_estimate', {}).get('mid', 0) -
                    before_result.get('repair_estimate', {}).get('mid', 0)
                )
            }

        return comparison

    def _compare_severity(self, before: str, after: str) -> str:
        """Compare severity levels."""
        levels = self.SEVERITY_LEVELS
        before_idx = levels.index(before) if before in levels else 0
        after_idx = levels.index(after) if after in levels else 0

        if after_idx > before_idx:
            return 'increased'
        elif after_idx < before_idx:
            return 'decreased'
        else:
            return 'unchanged'

    def generate_report(self, assessment: Dict, output_path: str = None) -> str:
        """Generate human-readable assessment report."""
        report = []
        report.append("=" * 50)
        report.append("DAMAGE ASSESSMENT REPORT")
        report.append("=" * 50)
        report.append(f"Timestamp: {assessment.get('timestamp', 'N/A')}")
        report.append(f"Source: {assessment.get('source', 'N/A')}")
        report.append(f"Type: {assessment.get('damage_type', 'vehicle').title()}")
        report.append("")

        # Severity
        severity = assessment.get('severity', 'unknown')
        report.append(f"Severity: {severity.upper()}")
        report.append("")

        # Damage classification
        classification = assessment.get('classification', {})
        report.append("Detected Damage:")
        for dtype in classification.get('detected_types', []):
            score = classification.get('confidence_scores', {}).get(dtype, 0)
            report.append(f"  - {dtype}: {score:.0%} confidence")
        report.append(f"Primary Damage: {classification.get('primary_damage', 'unknown')}")
        report.append("")

        # Repair estimate
        estimate = assessment.get('repair_estimate', {})
        if estimate.get('mid', 0) > 0:
            report.append("Repair Estimate:")
            report.append(f"  Low:  ${estimate.get('low', 0):,}")
            report.append(f"  Mid:  ${estimate.get('mid', 0):,}")
            report.append(f"  High: ${estimate.get('high', 0):,}")
        report.append("")

        # Confidence
        report.append(f"Assessment Confidence: {assessment.get('confidence', 0):.0%}")
        report.append("=" * 50)

        report_text = "\n".join(report)

        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            print(f"Report saved to: {output_path}")

        return report_text


def create_sample_damage_image(damage_type: str = 'scratch') -> np.ndarray:
    """Create a sample damage image for testing."""
    # Create base image (car-like gray)
    img = np.ones((400, 600, 3), dtype=np.uint8) * 128

    # Add damage based on type
    if damage_type == 'scratch':
        # Add scratch lines
        for _ in range(3):
            x1 = np.random.randint(100, 500)
            y1 = np.random.randint(100, 300)
            x2 = x1 + np.random.randint(50, 150)
            y2 = y1 + np.random.randint(-30, 30)
            cv2.line(img, (x1, y1), (x2, y2), (50, 50, 50), 2)

    elif damage_type == 'dent':
        # Add circular darker regions
        for _ in range(2):
            cx, cy = np.random.randint(150, 450), np.random.randint(100, 300)
            cv2.circle(img, (cx, cy), np.random.randint(30, 60), (80, 80, 80), -1)

    elif damage_type == 'crack':
        # Add crack pattern
        pts = np.array([[200, 200], [250, 220], [280, 200], [320, 250], [350, 230]], np.int32)
        cv2.polylines(img, [pts], False, (30, 30, 30), 3)

    return img


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Damage Assessment & Estimation"
    )
    parser.add_argument(
        "input",
        nargs='?',
        help="Input image file or directory"
    )
    parser.add_argument(
        "-t", "--type",
        choices=['vehicle', 'property'],
        default='vehicle',
        help="Damage type to assess"
    )
    parser.add_argument(
        "-m", "--model",
        help="Path to ONNX model"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output directory for results"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=('BEFORE', 'AFTER'),
        help="Compare before and after images"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample images"
    )

    args = parser.parse_args()

    # Initialize assessor
    assessor = DamageAssessor(
        model_path=args.model,
        damage_type=args.type
    )

    if args.demo:
        print("Running damage assessment demo...")
        print(f"Damage type: {args.type}")
        print()

        # Create sample images
        sample_path = "sample_damage.png"
        sample_img = create_sample_damage_image('scratch')
        cv2.imwrite(sample_path, sample_img)
        print(f"Created sample image: {sample_path}")

        # Assess
        result = assessor.assess_image(sample_path)
        print("\n" + "="*50)
        print("ASSESSMENT RESULTS")
        print("="*50)
        print(json.dumps(result, indent=2, default=str))

        # Generate report
        print("\n" + assessor.generate_report(result))

        # Cleanup
        os.remove(sample_path)
        return 0

    if args.compare:
        before_path, after_path = args.compare
        print(f"Comparing images: {before_path} vs {after_path}")

        result = assessor.compare_images(before_path, after_path)

        if args.output:
            os.makedirs(args.output, exist_ok=True)
            output_file = os.path.join(args.output, "comparison_report.json")
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            print(f"Results saved to: {output_file}")
        else:
            print(json.dumps(result, indent=2, default=str))

        return 0

    if args.input:
        input_path = Path(args.input)

        if input_path.is_file():
            result = assessor.assess_image(str(input_path))

            if args.output:
                os.makedirs(args.output, exist_ok=True)
                output_file = os.path.join(args.output, f"{input_path.stem}_assessment.json")
                with open(output_file, 'w') as f:
                    json.dump(result, f, indent=2, default=str)
                print(f"Results saved to: {output_file}")
            else:
                print(json.dumps(result, indent=2, default=str))

        elif input_path.is_dir():
            results = []
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

            for file in input_path.iterdir():
                if file.suffix.lower() in image_extensions:
                    print(f"Processing: {file.name}")
                    result = assessor.assess_image(str(file))
                    results.append(result)

            if args.output:
                os.makedirs(args.output, exist_ok=True)
                output_file = os.path.join(args.output, "batch_assessment.json")
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=2, default=str)
                print(f"\nProcessed {len(results)} images")
                print(f"Results saved to: {output_file}")
            else:
                print(json.dumps(results, indent=2, default=str))

        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())