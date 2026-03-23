"""
Property Risk Assessment Tool
Computer vision tool for property risk assessment from images/videos
"""

import os
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


class PropertyRiskAssessor:
    """Property risk assessment from images."""

    # Risk factors and their weights
    RISK_FACTORS = {
        'roof_condition': {
            'weight': 0.25,
            'values': {'new': 0, 'good': 1, 'fair': 2, 'poor': 3, 'damaged': 4}
        },
        'structural_issues': {
            'weight': 0.20,
            'values': {'none': 0, 'minor': 1, 'moderate': 2, 'severe': 3}
        },
        'fire_risk': {
            'weight': 0.15,
            'values': {'low': 0, 'moderate': 1, 'high': 2, 'extreme': 3}
        },
        'flood_risk': {
            'weight': 0.15,
            'values': {'low': 0, 'moderate': 1, 'high': 2, 'extreme': 3}
        },
        'security_features': {
            'weight': 0.10,
            'values': {'full': 0, 'partial': 1, 'minimal': 2, 'none': 3}
        },
        'property_age': {
            'weight': 0.10,
            'values': {'new': 0, 'modern': 1, 'older': 2, 'historic': 3}
        },
        'proximity_risks': {
            'weight': 0.05,
            'values': {'none': 0, 'low': 1, 'moderate': 2, 'high': 3}
        }
    }

    # Detection thresholds
    DETECTION_THRESHOLDS = {
        'crack_density': 0.01,  # Cracks per pixel
        'vegetation_coverage': 0.15,  # Vegetation near structure
        'water_stain_ratio': 0.05,  # Water stain coverage
        'rust_ratio': 0.02  # Rust coverage
    }

    def __init__(self, model_path: str = None):
        """
        Initialize property risk assessor.

        Args:
            model_path: Path to ONNX model (optional)
        """
        self.onnx_session = None

        if model_path and HAS_ONNX:
            self.load_model(model_path)

    def load_model(self, path: str):
        """Load ONNX model for property analysis."""
        if HAS_ONNX:
            self.onnx_session = ort.InferenceSession(path)
            print(f"✓ ONNX model loaded: {path}")

    def assess_property(self, image_path: str, property_data: Dict = None) -> Dict:
        """
        Assess property risk from image.

        Args:
            image_path: Path to property image
            property_data: Additional property data (optional)

        Returns:
            Assessment results
        """
        if not os.path.exists(image_path):
            return {"error": f"Image not found: {image_path}"}

        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return {"error": f"Could not read image: {image_path}"}

        # Analyze image
        analysis = self._analyze_image(image)

        # Detect risk factors
        detected_risks = self._detect_risk_factors(image, analysis)

        # Calculate risk score
        risk_score = self._calculate_risk_score(detected_risks, property_data)

        # Generate recommendations
        recommendations = self._generate_recommendations(detected_risks, risk_score)

        return {
            "source": image_path,
            "timestamp": datetime.now().isoformat(),
            "image_analysis": analysis,
            "detected_risks": detected_risks,
            "risk_score": risk_score,
            "risk_grade": self._get_risk_grade(risk_score),
            "recommendations": recommendations,
            "property_data": property_data
        }

    def _analyze_image(self, image: np.ndarray) -> Dict:
        """Analyze property image for features."""
        analysis = {
            "dimensions": {"width": image.shape[1], "height": image.shape[0]},
            "color_analysis": {},
            "texture_analysis": {},
            "detected_elements": []
        }

        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Color analysis
        analysis["color_analysis"] = {
            "dominant_colors": self._get_dominant_colors(image),
            "brightness": float(np.mean(gray)),
            "contrast": float(np.std(gray))
        }

        # Texture analysis
        analysis["texture_analysis"] = {
            "edge_density": self._calculate_edge_density(gray),
            "texture_variance": float(np.var(gray))
        }

        # Detect elements
        elements = []

        # Detect roof (top portion of image)
        roof_region = image[:image.shape[0]//3, :]
        roof_analysis = self._analyze_roof(roof_region)
        elements.append({"type": "roof", "analysis": roof_analysis})

        # Detect vegetation
        vegetation_mask = self._detect_vegetation(hsv)
        vegetation_coverage = np.sum(vegetation_mask > 0) / vegetation_mask.size
        elements.append({
            "type": "vegetation",
            "coverage": float(vegetation_coverage),
            "fire_risk": "high" if vegetation_coverage > 0.3 else "moderate" if vegetation_coverage > 0.1 else "low"
        })

        # Detect structural elements
        structural = self._detect_structural_issues(gray)
        elements.append({"type": "structural", "analysis": structural})

        # Detect water damage indicators
        water_damage = self._detect_water_damage(image, hsv)
        elements.append({"type": "water_damage", "analysis": water_damage})

        analysis["detected_elements"] = elements

        return analysis

    def _get_dominant_colors(self, image: np.ndarray, n_colors: int = 5) -> List[Dict]:
        """Get dominant colors in image."""
        # Reshape for k-means
        pixels = image.reshape(-1, 3)

        # Simple color quantization
        colors = []
        for i in range(n_colors):
            # Sample random pixels
            sample = pixels[np.random.choice(len(pixels), min(1000, len(pixels)), replace=False)]
            mean_color = np.mean(sample, axis=0)
            colors.append({
                "bgr": [int(c) for c in mean_color],
                "name": self._color_name(mean_color)
            })

        return colors

    def _color_name(self, bgr: np.ndarray) -> str:
        """Get color name from BGR values."""
        b, g, r = bgr

        if r > 200 and g > 200 and b > 200:
            return "white"
        elif r < 50 and g < 50 and b < 50:
            return "black"
        elif r > 200 and g < 100 and b < 100:
            return "red"
        elif r < 100 and g > 200 and b < 100:
            return "green"
        elif r < 100 and g < 100 and b > 200:
            return "blue"
        elif r > 200 and g > 200 and b < 100:
            return "yellow"
        elif r > 200 and g > 100 and b < 100:
            return "orange"
        elif r > 150 and g > 100 and b < 100:
            return "brown"
        else:
            return "gray"

    def _calculate_edge_density(self, gray: np.ndarray) -> float:
        """Calculate edge density as texture measure."""
        edges = cv2.Canny(gray, 50, 150)
        return float(np.sum(edges > 0) / edges.size)

    def _analyze_roof(self, roof_region: np.ndarray) -> Dict:
        """Analyze roof condition."""
        gray = cv2.cvtColor(roof_region, cv2.COLOR_BGR2GRAY)

        # Detect edges (potential damage)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Detect discoloration
        hsv = cv2.cvtColor(roof_region, cv2.COLOR_BGR2HSV)
        saturation = np.mean(hsv[:, :, 1])

        # Assess condition
        if edge_density < 0.02 and saturation < 50:
            condition = "good"
        elif edge_density < 0.05 and saturation < 100:
            condition = "fair"
        elif edge_density < 0.1:
            condition = "poor"
        else:
            condition = "damaged"

        return {
            "condition": condition,
            "edge_density": float(edge_density),
            "discoloration": float(saturation),
            "estimated_age": "new" if condition == "good" else "older" if condition == "fair" else "needs_replacement"
        }

    def _detect_vegetation(self, hsv: np.ndarray) -> np.ndarray:
        """Detect vegetation in image."""
        # Green color range
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])

        return cv2.inRange(hsv, lower_green, upper_green)

    def _detect_structural_issues(self, gray: np.ndarray) -> Dict:
        """Detect structural issues from grayscale image."""
        # Detect cracks using edge detection
        edges = cv2.Canny(gray, 100, 200)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Analyze contour shapes for cracks
        crack_like = 0
        for contour in contours:
            # Cracks tend to be long and thin
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / (min(w, h) + 1)
            if aspect_ratio > 5:  # Long thin shapes
                crack_like += 1

        # Detect straight lines (potential structural elements)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=50, maxLineGap=10)
        line_count = len(lines) if lines is not None else 0

        return {
            "crack_indicators": crack_like,
            "structural_lines": line_count,
            "issues_detected": crack_like > 5 or line_count < 10
        }

    def _detect_water_damage(self, image: np.ndarray, hsv: np.ndarray) -> Dict:
        """Detect water damage indicators."""
        # Water stains tend to be brown/yellow
        lower_stain = np.array([15, 30, 50])
        upper_stain = np.array([35, 150, 200])

        stain_mask = cv2.inRange(hsv, lower_stain, upper_stain)
        stain_coverage = np.sum(stain_mask > 0) / stain_mask.size

        # Mold tends to be dark green/black
        lower_mold = np.array([35, 50, 20])
        upper_mold = np.array([85, 255, 100])

        mold_mask = cv2.inRange(hsv, lower_mold, upper_mold)
        mold_coverage = np.sum(mold_mask > 0) / mold_mask.size

        return {
            "stain_coverage": float(stain_coverage),
            "mold_coverage": float(mold_coverage),
            "water_damage_detected": stain_coverage > 0.02 or mold_coverage > 0.01
        }

    def _detect_risk_factors(self, image: np.ndarray, analysis: Dict) -> Dict:
        """Detect risk factors from analysis."""
        risks = {}

        # Roof condition
        for element in analysis.get("detected_elements", []):
            if element["type"] == "roof":
                risks["roof_condition"] = element["analysis"]["condition"]

            elif element["type"] == "vegetation":
                risks["fire_risk"] = element["fire_risk"]

            elif element["type"] == "structural":
                risks["structural_issues"] = "moderate" if element["analysis"]["issues_detected"] else "none"

            elif element["type"] == "water_damage":
                risks["water_damage"] = "detected" if element["analysis"]["water_damage_detected"] else "none"

        return risks

    def _calculate_risk_score(self, detected_risks: Dict, property_data: Dict = None) -> float:
        """Calculate overall risk score (0-100)."""
        score = 0

        # Add detected risk scores
        for factor, value in detected_risks.items():
            if factor in self.RISK_FACTORS:
                factor_config = self.RISK_FACTORS[factor]
                weight = factor_config["weight"]
                values = factor_config["values"]

                if value in values:
                    score += values[value] * weight * 25  # Scale to 0-100

        # Add property data risks
        if property_data:
            # Flood zone
            if property_data.get("flood_zone"):
                score += 15

            # Fire zone
            if property_data.get("fire_zone"):
                score += 10

            # Property age
            age = property_data.get("property_age", 0)
            if age > 50:
                score += 10
            elif age > 30:
                score += 5

            # Previous claims
            claims = property_data.get("previous_claims", 0)
            score += min(claims * 5, 20)

        return min(score, 100)

    def _get_risk_grade(self, score: float) -> str:
        """Get risk grade from score."""
        if score < 20:
            return "A"  # Low risk
        elif score < 40:
            return "B"  # Moderate risk
        elif score < 60:
            return "C"  # Average risk
        elif score < 80:
            return "D"  # High risk
        else:
            return "F"  # Very high risk

    def _generate_recommendations(self, detected_risks: Dict, risk_score: float) -> List[str]:
        """Generate risk mitigation recommendations."""
        recommendations = []

        if detected_risks.get("roof_condition") in ["poor", "damaged"]:
            recommendations.append("Schedule roof inspection and consider replacement")

        if detected_risks.get("fire_risk") in ["high", "extreme"]:
            recommendations.append("Create defensible space around property - remove vegetation within 30 feet")

        if detected_risks.get("structural_issues") == "moderate":
            recommendations.append("Hire structural engineer for detailed assessment")

        if detected_risks.get("water_damage") == "detected":
            recommendations.append("Investigate water intrusion source and repair")

        if risk_score > 60:
            recommendations.append("Consider additional insurance coverage or risk mitigation measures")

        if not recommendations:
            recommendations.append("Property appears to be in good condition - continue regular maintenance")

        return recommendations

    def assess_batch(self, image_paths: List[str], output_dir: str = None) -> List[Dict]:
        """
        Assess multiple properties.

        Args:
            image_paths: List of image paths
            output_dir: Output directory for results

        Returns:
            List of assessment results
        """
        results = []

        for path in image_paths:
            print(f"Assessing: {path}")
            result = self.assess_property(path)
            results.append(result)

            if output_dir and "error" not in result:
                os.makedirs(output_dir, exist_ok=True)
                output_file = os.path.join(output_dir, f"{Path(path).stem}_assessment.json")
                with open(output_file, 'w') as f:
                    json.dump(result, f, indent=2, default=str)

        return results

    def generate_report(self, assessment: Dict) -> str:
        """Generate human-readable assessment report."""
        report = []
        report.append("=" * 50)
        report.append("PROPERTY RISK ASSESSMENT REPORT")
        report.append("=" * 50)
        report.append(f"Source: {assessment.get('source', 'N/A')}")
        report.append(f"Timestamp: {assessment.get('timestamp', 'N/A')}")
        report.append("")

        # Risk Score
        score = assessment.get("risk_score", 0)
        grade = assessment.get("risk_grade", "N/A")
        report.append(f"Risk Score: {score:.1f}/100")
        report.append(f"Risk Grade: {grade}")
        report.append("")

        # Detected Risks
        report.append("DETECTED RISKS:")
        for risk, value in assessment.get("detected_risks", {}).items():
            report.append(f"  - {risk.replace('_', ' ').title()}: {value}")
        report.append("")

        # Recommendations
        report.append("RECOMMENDATIONS:")
        for rec in assessment.get("recommendations", []):
            report.append(f"  • {rec}")
        report.append("")

        # Image Analysis
        analysis = assessment.get("image_analysis", {})
        if analysis:
            report.append("IMAGE ANALYSIS:")
            report.append(f"  Dimensions: {analysis.get('dimensions', {})}")
            color = analysis.get("color_analysis", {})
            report.append(f"  Brightness: {color.get('brightness', 0):.1f}")
            report.append(f"  Contrast: {color.get('contrast', 0):.1f}")
            report.append("")

        report.append("=" * 50)

        return "\n".join(report)


def create_sample_property_image() -> np.ndarray:
    """Create a sample property image for testing."""
    # Create a simple house-like image
    img = np.ones((400, 600, 3), dtype=np.uint8) * 200  # Gray background

    # Sky (top)
    img[:100, :] = [200, 150, 100]  # Light blue

    # Ground (bottom)
    img[300:, :] = [50, 100, 50]  # Green

    # House body
    cv2.rectangle(img, (150, 200), (450, 350), (180, 180, 180), -1)

    # Roof
    pts = np.array([[150, 200], [300, 100], [450, 200]], np.int32)
    cv2.fillPoly(img, [pts], (100, 50, 50))  # Brown roof

    # Door
    cv2.rectangle(img, (270, 270), (330, 350), (50, 30, 20), -1)

    # Windows
    cv2.rectangle(img, (180, 230), (240, 280), (200, 200, 255), -1)
    cv2.rectangle(img, (360, 230), (420, 280), (200, 200, 255), -1)

    # Add some vegetation
    cv2.circle(img, (100, 350), 30, (30, 80, 30), -1)
    cv2.circle(img, (500, 350), 35, (30, 80, 30), -1)

    return img


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Property Risk Assessment Tool"
    )
    parser.add_argument(
        "input",
        nargs='?',
        help="Input image file or directory"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output directory for results"
    )
    parser.add_argument(
        "-m", "--model",
        help="Path to ONNX model"
    )
    parser.add_argument(
        "--property-data",
        help="JSON file with additional property data"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample image"
    )

    args = parser.parse_args()

    assessor = PropertyRiskAssessor(model_path=args.model)

    if args.demo:
        print("Running property risk assessment demo...")

        # Create sample image
        sample = create_sample_property_image()
        sample_path = "sample_property.png"
        cv2.imwrite(sample_path, sample)
        print(f"Created sample image: {sample_path}")

        # Assess
        result = assessor.assess_property(sample_path)
        print("\n" + "="*50)
        print("ASSESSMENT RESULTS")
        print("="*50)
        print(json.dumps(result, indent=2, default=str))

        # Generate report
        print("\n" + assessor.generate_report(result))

        # Cleanup
        os.remove(sample_path)
        return 0

    if args.input:
        input_path = Path(args.input)

        # Load property data if provided
        property_data = None
        if args.property_data:
            with open(args.property_data, 'r') as f:
                property_data = json.load(f)

        if input_path.is_file():
            result = assessor.assess_property(str(input_path), property_data)

            if args.output:
                os.makedirs(args.output, exist_ok=True)
                output_file = os.path.join(args.output, f"{input_path.stem}_assessment.json")
                with open(output_file, 'w') as f:
                    json.dump(result, f, indent=2, default=str)
                print(f"Results saved to: {output_file}")
            else:
                print(json.dumps(result, indent=2, default=str))

        elif input_path.is_dir():
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            image_paths = [
                str(f) for f in input_path.iterdir()
                if f.suffix.lower() in image_extensions
            ]

            results = assessor.assess_batch(image_paths, args.output)
            print(f"\nAssessed {len(results)} properties")

        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    exit(main())