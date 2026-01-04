"""
Smart Invoice Table Extractor with Gemini API (New SDK)
Combines Vision API OCR with Gemini's understanding for perfect table extraction
"""

from google.cloud import vision
from google.oauth2 import service_account
import pandas as pd
from typing import List, Dict, Tuple
import json
from pathlib import Path
from google import genai
from google.genai import types

# =============================================================================
# CONFIGURATION
# =============================================================================

SERVICE_ACCOUNT_KEY_PATH = (
    r"C:\Users\LAPTOP BD\Downloads\document ai\fariya-sanbox-credit-f0e22e542c27.json"
)
INVOICE_PATH = "5.jfif"

# Your Gemini API key
GEMINI_API_KEY = "AIzaSyDZou2VoT3HRisbgRpsoBOqmCwBLKFzCQk"

# Supported Gemini models

AVAILABLE_MODELS = [
    "gemini-2.0-flash-exp",
    "gemini-1.5-flash-latest",
    "gemini-1.5-pro-latest",
]


# =============================================================================
# ENHANCED TABLE EXTRACTOR WITH GEMINI
# =============================================================================


class GeminiTableExtractor:
    """Vision API for OCR + Gemini API for intelligent table formatting"""

    def __init__(self, vision_key_path: str, gemini_api_key: str):
        # Initialize Vision API with service account
        self.vision_credentials = service_account.Credentials.from_service_account_file(
            vision_key_path
        )
        self.vision_client = vision.ImageAnnotatorClient(
            credentials=self.vision_credentials
        )

        # Initialize Gemini with API key (new SDK)
        self.gemini_client = genai.Client(api_key=gemini_api_key)

        # Choose model
        self.gemini_model_name = AVAILABLE_MODELS[0]  # gemini-1.5-flash

        print(f"✓ Using Gemini model: {self.gemini_model_name}")
        print("✓ Vision API Initialized")
        print("✓ Gemini API Initialized")
        print("✓ Ready for enhanced Bengali table extraction")

    # -------------------------------------------------------------------------
    # METHOD 1: Use Gemini to directly extract tables from image
    # -------------------------------------------------------------------------
    def extract_with_gemini(self, file_path: str) -> Dict:
        """Use Gemini's vision to directly understand and extract tables"""

        print("\n" + "=" * 100)
        print("🤖 Using Gemini for intelligent table extraction")
        print("=" * 100)

        # Read image as bytes
        with open(file_path, "rb") as f:
            image_bytes = f.read()

        prompt = """
        Analyze this invoice/document image carefully and extract ALL tables.

        For each table you find:
        1. Identify the headers/column names
        2. Extract all rows of data
        3. Preserve Bengali text exactly as it appears
        4. Maintain the structure and alignment

        Return the data in this JSON format:
        {
            "tables": [
                {
                    "table_number": 1,
                    "headers": ["Column1", "Column2", ...],
                    "rows": [
                        ["cell1", "cell2", ...],
                        ["cell1", "cell2", ...]
                    ]
                }
            ]
        }

        Be extremely accurate with Bengali characters (বাংলা) and numbers.
        """

        # Generate content with image using new SDK
        response = self.gemini_client.models.generate_content(
            model=self.gemini_model_name,
            contents=[
                types.Part(text=prompt),
                types.Part(
                    inline_data=types.Blob(mime_type="image/jpeg", data=image_bytes)
                ),
            ],
        )

        text_output = response.text
        print("✓ Gemini analysis complete")
        return self._parse_gemini_response(text_output)

    # -------------------------------------------------------------------------
    # METHOD 2: Use Gemini to format Vision API results
    # -------------------------------------------------------------------------
    def extract_with_vision_then_gemini(self, file_path: str) -> Dict:
        """Vision API extracts text, Gemini formats it into tables"""

        print("\n" + "=" * 100)
        print("🔍 Step 1: Vision API extracts text")
        print("=" * 100)

        full_text, words_data = self._extract_text_with_coordinates(file_path)

        print("\n" + "=" * 100)
        print("🤖 Step 2: Gemini structures the data")
        print("=" * 100)

        prompt = f"""
        I have extracted text from a document using OCR. Please analyze this text and identify any tables.
        Structure the data properly into tables with headers and rows.

        Extracted text:
        {full_text}

        Return the data in this JSON format:
        {{
            "tables": [
                {{
                    "table_number": 1,
                    "headers": ["Column1", "Column2", ...],
                    "rows": [
                        ["cell1", "cell2", ...],
                        ["cell1", "cell2", ...]
                    ]
                }}
            ]
        }}

        Preserve all Bengali text exactly. Be very careful with numbers and Bengali characters.
        """

        response = self.gemini_client.models.generate_content(
            model=self.gemini_model_name, contents=prompt
        )

        text_output = response.text
        print("✓ Gemini formatting complete")
        return self._parse_gemini_response(text_output)

    # -------------------------------------------------------------------------
    # METHOD 3: Hybrid - Vision coordinates + Gemini validation
    # -------------------------------------------------------------------------
    def extract_hybrid(self, file_path: str) -> Dict:
        """Best of both: coordinate-based extraction + Gemini validation"""

        full_text, words_data = self._extract_text_with_coordinates(file_path)
        table_data = self._detect_table_structure(words_data)

        print("\n🤖 Validating with Gemini...")

        prompt = f"""
        I extracted a table from an invoice using coordinates. Please validate and improve it.

        Current extraction:
        {json.dumps(table_data, ensure_ascii=False, indent=2)}

        Please:
        1. Verify the structure is correct
        2. Fix any misaligned cells
        3. Ensure headers are properly identified
        4. Correct any obvious OCR errors in Bengali text

        Return improved table in JSON format with "tables" array containing objects with "headers" and "rows".
        """

        response = self.gemini_client.models.generate_content(
            model=self.gemini_model_name, contents=prompt
        )

        text_output = response.text
        return self._parse_gemini_table_validation(text_output, table_data)

    # -------------------------------------------------------------------------
    # Helper: Vision API text extraction
    # -------------------------------------------------------------------------
    def _extract_text_with_coordinates(self, file_path: str) -> Tuple[str, List[Dict]]:
        with open(file_path, "rb") as f:
            image = vision.Image(content=f.read())

        response = self.vision_client.document_text_detection(image=image)
        if response.error.message:
            raise RuntimeError(response.error.message)

        full_text = response.full_text_annotation.text
        words_data = []

        for page in response.full_text_annotation.pages:
            for block in page.blocks:
                for paragraph in block.paragraphs:
                    for word in paragraph.words:
                        text = "".join(s.text for s in word.symbols)
                        v = word.bounding_box.vertices
                        x1, y1 = v[0].x or 0, v[0].y or 0
                        x2, y2 = v[2].x or x1, v[2].y or y1
                        words_data.append(
                            {
                                "text": text,
                                "x": x1,
                                "y": y1,
                                "x_end": x2,
                                "y_end": y2,
                                "confidence": word.confidence,
                            }
                        )

        print(f"✓ Words extracted: {len(words_data)}")
        return full_text, words_data

    # -------------------------------------------------------------------------
    # Helper: Table detection from coordinates
    # -------------------------------------------------------------------------
    def _detect_table_structure(self, words_data: List[Dict]) -> List[List[str]]:
        if not words_data:
            return []

        words = sorted(words_data, key=lambda w: (w["y"], w["x"]))
        rows = []
        current_row = [words[0]]
        current_y = words[0]["y"]
        y_tolerance = 15

        for w in words[1:]:
            if abs(w["y"] - current_y) <= y_tolerance:
                current_row.append(w)
            else:
                rows.append(current_row)
                current_row = [w]
                current_y = w["y"]

        rows.append(current_row)

        x_positions = sorted(set(w["x"] for r in rows for w in r))
        boundaries = [0]
        x_gap_threshold = 30
        for i in range(len(x_positions) - 1):
            if x_positions[i + 1] - x_positions[i] > x_gap_threshold:
                boundaries.append(x_positions[i + 1])
        max_x = max(w["x_end"] for w in words_data)
        boundaries.append(max_x + 100)

        table = []
        for row in rows:
            cells = [[] for _ in range(len(boundaries) - 1)]
            row = sorted(row, key=lambda w: w["x"])
            for word in row:
                for i in range(len(boundaries) - 1):
                    if boundaries[i] <= word["x"] < boundaries[i + 1]:
                        cells[i].append(word["text"])
                        break
            table.append([" ".join(c).strip() for c in cells])

        return table

    # -------------------------------------------------------------------------
    # Parse Gemini response
    # -------------------------------------------------------------------------
    def _parse_gemini_response(self, response_text: str) -> Dict:
        try:
            # Remove markdown code blocks if present
            cleaned = response_text.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(cleaned[start:end])
            else:
                print("⚠ Could not parse Gemini JSON, using raw response")
                return {"raw_response": response_text}
        except Exception as e:
            print(f"⚠ Error parsing Gemini response: {e}")
            return {"error": str(e), "raw_response": response_text}

    def _parse_gemini_table_validation(
        self, response_text: str, fallback: List[List[str]]
    ) -> Dict:
        try:
            parsed = self._parse_gemini_response(response_text)
            if "tables" in parsed:
                return parsed
            return {"tables": [{"rows": fallback}]}
        except:
            return {"tables": [{"rows": fallback}]}

    # -------------------------------------------------------------------------
    # Save results
    # -------------------------------------------------------------------------
    def save_results(self, data: Dict, output_prefix: str = "gemini"):
        if "tables" in data:
            for i, table in enumerate(data["tables"], 1):
                if "headers" in table and "rows" in table:
                    df = pd.DataFrame(table["rows"], columns=table["headers"])
                elif "rows" in table:
                    df = pd.DataFrame(table["rows"])
                else:
                    continue
                csv_file = f"{output_prefix}_table_{i}.csv"
                df.to_csv(csv_file, index=False, encoding="utf-8-sig")
                print(f"\n📊 Table {i}:\n{df.to_string(index=False)}")
                print(f"💾 Saved as {csv_file}")

        json_file = f"{output_prefix}_results.json"
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n✓ Full results saved to {json_file}")


# =============================================================================
# MAIN
# =============================================================================


def check_available_models():
    """Display supported Gemini models"""
    print("\n📋 Available Gemini Models:")
    print("=" * 100)
    for m in AVAILABLE_MODELS:
        print(f"  ✓ {m}")
    print()


def main():
    print("\nSMART TABLE EXTRACTOR WITH GEMINI API")
    print("=" * 100)

    check_available_models()

    if not Path(SERVICE_ACCOUNT_KEY_PATH).exists():
        raise FileNotFoundError(
            f"Vision API service account key not found at: {SERVICE_ACCOUNT_KEY_PATH}"
        )

    if not Path(INVOICE_PATH).exists():
        raise FileNotFoundError(f"Invoice image not found at: {INVOICE_PATH}")

    extractor = GeminiTableExtractor(SERVICE_ACCOUNT_KEY_PATH, GEMINI_API_KEY)

    # METHOD 1: Pure Gemini
    print("\n🎯 METHOD 1: Pure Gemini extraction")
    try:
        results1 = extractor.extract_with_gemini(INVOICE_PATH)
        extractor.save_results(results1, "method1_gemini")
    except Exception as e:
        print(f"❌ Method 1 failed: {e}")

    # METHOD 2: Vision + Gemini
    print("\n🎯 METHOD 2: Vision OCR + Gemini formatting")
    try:
        results2 = extractor.extract_with_vision_then_gemini(INVOICE_PATH)
        extractor.save_results(results2, "method2_vision_gemini")
    except Exception as e:
        print(f"❌ Method 2 failed: {e}")

    # METHOD 3: Hybrid
    print("\n🎯 METHOD 3: Hybrid with validation")
    try:
        results3 = extractor.extract_hybrid(INVOICE_PATH)
        extractor.save_results(results3, "method3_hybrid")
    except Exception as e:
        print(f"❌ Method 3 failed: {e}")


if __name__ == "__main__":
    main()
