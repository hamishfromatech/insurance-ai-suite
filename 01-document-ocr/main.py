"""
Document OCR & Claims Intake Processor
Extracts data from insurance forms, medical reports, and claim documents
"""

import os
import json
import argparse
from datetime import datetime
from pathlib import Path

try:
    from paddleocr import PaddleOCR
    HAS_PADDLE = True
except ImportError:
    HAS_PADDLE = False
    print("Warning: PaddleOCR not installed. Install with: uv sync")

import cv2
import numpy as np


class DocumentOCR:
    """Local OCR system for insurance document processing."""

    def __init__(self, use_gpu: bool = False):
        """Initialize OCR engine."""
        self.use_gpu = use_gpu
        self.ocr = None
        self._init_ocr()

    def _init_ocr(self):
        """Initialize the OCR engine."""
        if HAS_PADDLE:
            # Use mobile-optimized models for edge deployment
            self.ocr = PaddleOCR(
                use_angle_cls=True,
                lang='en',
                use_gpu=self.use_gpu,
                # Mobile models are smaller and faster
                det_model_dir=None,  # Will download PP-OCRv4 mobile det
                rec_model_dir=None,  # Will download PP-OCRv4 mobile rec
            )
            print("✓ PaddleOCR initialized (mobile models)")

    def process_image(self, image_path: str) -> dict:
        """
        Process an image and extract text.

        Args:
            image_path: Path to the image file

        Returns:
            Dictionary with extracted text and bounding boxes
        """
        if not os.path.exists(image_path):
            return {"error": f"Image not found: {image_path}"}

        # Read image
        image = cv2.imread(image_path)
        if image is None:
            return {"error": f"Could not read image: {image_path}"}

        # Preprocess image
        processed = self._preprocess_image(image)

        # Run OCR
        if self.ocr:
            results = self.ocr.ocr(processed, cls=True)
            return self._parse_results(results, image_path)
        else:
            # Fallback to basic OpenCV text detection
            return self._basic_text_detection(processed, image_path)

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for better OCR results."""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply adaptive thresholding for better text contrast
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # Denoise
        denoised = cv2.fastNlMeansDenoising(binary, None, 10, 7, 21)

        return denoised

    def _parse_results(self, results: list, image_path: str) -> dict:
        """Parse PaddleOCR results into structured format."""
        extracted = {
            "source": image_path,
            "timestamp": datetime.now().isoformat(),
            "text_blocks": [],
            "full_text": "",
            "fields": {}
        }

        if not results or not results[0]:
            return extracted

        for line in results[0]:
            box = line[0]  # Bounding box coordinates
            text = line[1][0]  # Recognized text
            confidence = line[1][1]  # Confidence score

            extracted["text_blocks"].append({
                "text": text,
                "confidence": round(confidence, 4),
                "bounding_box": box
            })
            extracted["full_text"] += text + "\n"

        # Extract common insurance fields
        extracted["fields"] = self._extract_fields(extracted["full_text"])

        return extracted

    def _basic_text_detection(self, image: np.ndarray, image_path: str) -> dict:
        """Basic text detection using OpenCV (fallback)."""
        # Simple contour-based text region detection
        contours, _ = cv2.findContours(
            image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        return {
            "source": image_path,
            "timestamp": datetime.now().isoformat(),
            "text_blocks": [],
            "full_text": "",
            "fields": {},
            "note": "PaddleOCR not available. Install for full OCR capabilities."
        }

    def _extract_fields(self, text: str) -> dict:
        """Extract common insurance form fields from text."""
        import re

        fields = {}

        # Claim number patterns
        claim_match = re.search(r'claim\s*(?:number|no|#)?[:\s]*([A-Z0-9-]+)', text, re.I)
        if claim_match:
            fields["claim_number"] = claim_match.group(1)

        # Policy number patterns
        policy_match = re.search(r'policy\s*(?:number|no|#)?[:\s]*([A-Z0-9-]+)', text, re.I)
        if policy_match:
            fields["policy_number"] = policy_match.group(1)

        # Date patterns
        date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', text)
        if date_match:
            fields["date"] = date_match.group(1)

        # Amount patterns
        amount_match = re.search(r'\$[\d,]+(?:\.\d{2})?', text)
        if amount_match:
            fields["amount"] = amount_match.group(0)

        # Name patterns (simple)
        name_match = re.search(r'(?:name|insured)[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', text, re.I)
        if name_match:
            fields["insured_name"] = name_match.group(1)

        return fields

    def process_directory(self, dir_path: str, output_dir: str = None) -> list:
        """
        Process all images in a directory.

        Args:
            dir_path: Directory containing images
            output_dir: Directory to save results (optional)

        Returns:
            List of extraction results
        """
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        results = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

        for file in Path(dir_path).iterdir():
            if file.suffix.lower() in image_extensions:
                print(f"Processing: {file.name}")
                result = self.process_image(str(file))
                results.append(result)

                if output_dir:
                    output_file = Path(output_dir) / f"{file.stem}_ocr.json"
                    with open(output_file, 'w') as f:
                        json.dump(result, f, indent=2, default=str)

        return results

    def classify_document(self, text: str) -> str:
        """Classify document type based on content."""
        text_lower = text.lower()

        if any(kw in text_lower for kw in ['claim', 'loss', 'damage', 'accident']):
            return "claim_form"
        elif any(kw in text_lower for kw in ['policy', 'coverage', 'premium']):
            return "policy_document"
        elif any(kw in text_lower for kw in ['medical', 'diagnosis', 'treatment', 'patient']):
            return "medical_record"
        elif any(kw in text_lower for kw in ['invoice', 'bill', 'amount due']):
            return "invoice"
        elif any(kw in text_lower for kw in ['id', 'license', 'identification']):
            return "identification"
        else:
            return "unknown"


def create_sample_document():
    """Create a sample insurance form image for testing."""
    # Create a simple test image with text
    img = np.ones((800, 600, 3), dtype=np.uint8) * 255

    # Add text (simulated form)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "INSURANCE CLAIM FORM", (150, 50), font, 1.2, (0, 0, 0), 2)
    cv2.putText(img, "Claim Number: CLM-2024-00123", (50, 120), font, 0.7, (0, 0, 0), 1)
    cv2.putText(img, "Policy Number: POL-987654", (50, 160), font, 0.7, (0, 0, 0), 1)
    cv2.putText(img, "Date: 03/23/2026", (50, 200), font, 0.7, (0, 0, 0), 1)
    cv2.putText(img, "Insured Name: John Smith", (50, 240), font, 0.7, (0, 0, 0), 1)
    cv2.putText(img, "Claim Amount: $5,250.00", (50, 280), font, 0.7, (0, 0, 0), 1)
    cv2.putText(img, "Description: Vehicle collision damage", (50, 320), font, 0.7, (0, 0, 0), 1)

    return img


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Document OCR & Claims Intake Processor"
    )
    parser.add_argument(
        "input",
        help="Input image file or directory"
    )
    parser.add_argument(
        "-o", "--output",
        help="Output directory for results"
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Use GPU for processing"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with sample document"
    )

    args = parser.parse_args()

    # Initialize OCR
    ocr = DocumentOCR(use_gpu=args.gpu)

    if args.demo:
        print("Running demo with sample document...")
        # Create sample image
        sample = create_sample_document()
        sample_path = "sample_claim_form.png"
        cv2.imwrite(sample_path, sample)
        print(f"Created sample: {sample_path}")

        # Process
        result = ocr.process_image(sample_path)
        print("\n" + "="*50)
        print("EXTRACTION RESULTS")
        print("="*50)
        print(json.dumps(result, indent=2, default=str))

        # Classify
        doc_type = ocr.classify_document(result.get("full_text", ""))
        print(f"\nDocument Classification: {doc_type}")

        # Cleanup
        os.remove(sample_path)
        return

    # Process input
    input_path = Path(args.input)

    if input_path.is_file():
        result = ocr.process_image(str(input_path))
        print(json.dumps(result, indent=2, default=str))

        if args.output:
            output_file = Path(args.output) / f"{input_path.stem}_ocr.json"
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            print(f"\nResults saved to: {output_file}")

    elif input_path.is_dir():
        results = ocr.process_directory(str(input_path), args.output)
        print(f"\nProcessed {len(results)} documents")

        for r in results:
            doc_type = ocr.classify_document(r.get("full_text", ""))
            print(f"  - {Path(r['source']).name}: {doc_type}")

    else:
        print(f"Error: Input not found: {args.input}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
