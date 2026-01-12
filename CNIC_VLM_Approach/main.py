from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import ollama
import tempfile
import os
from PIL import Image
import json

app = FastAPI()

# Pre-defined prompt optimized for CNIC detection




CNIC_DETECTION_PROMPT = """
You are detecting Pakistani CNIC (National ID Card) images. Be VERY SPECIFIC.

## MUST-HAVE FEATURES (ALL REQUIRED):
1. **MUST have "IDENTITY CARD" or "شناختی کارڈ" text** - Not "DRIVERS LICENSE", "LICENSE", "PASSPORT", "VISA"
2. **MUST have 13-digit CNIC number** in format: 12345-6789012-3 (with hyphens or spaces)
3. **MUST have NADRA or Government of Pakistan reference**

## REJECT IMMEDIATELY IF:
- Contains "DRIVERS LICENSE", "DRIVING LICENCE", "ڈرائیونگ لائسنس"
- Contains "PASSPORT", "پاسپورٹ" 
- Contains "LICENSE" without "IDENTITY CARD"
- Main header says "LICENSE" not "IDENTITY CARD"

## VISUAL CLUES (CNIC vs License):
- CNIC: Usually says "NATIONAL IDENTITY CARD" or "IDENTITY CARD"
- License: Says "DRIVERS LICENSE" or "DRIVING LICENSE"
- CNIC: Often has green/blue design
- License: May have different color schemes

## RESPONSE:
{
  "is_cnic": true/false,
  "confidence": "high"/"medium"/"low",
  "reasoning": "Brief: [Is it IDENTITY CARD or LICENSE?] [CNIC number?]",
  "image_text": "Extracted text"
}

## BE STRICT:
- If it says "LICENSE" anywhere → is_cnic: false
- No CNIC number → is_cnic: false
- Only if clearly "IDENTITY CARD" with CNIC number → is_cnic: true
"""

def analyze_with_vlm(image_path: str) -> dict:
    """Analyze image using LLaVA VLM"""
    try:
        response = ollama.chat(
            model='llava',
            messages=[{
                'role': 'user',
                'content': CNIC_DETECTION_PROMPT,
                'images': [image_path]
            }],
            options={
                'temperature': 0.1,  # Low temperature for consistent responses
                'max_tokens': 200
            }
        )
        
        # Parse the JSON response
        content = response['message']['content'].strip()
        
        # Extract JSON from response
        try:
            # Handle cases where model adds extra text around JSON
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            if start_idx != -1 and end_idx != -1:
                json_str = content[start_idx:end_idx]
                result = json.loads(json_str)
                return result
            else:
                # Fallback parsing
                is_cnic = 'yes' in content.lower() or '"is_cnic": true' in content.lower()
                return {
                    'is_cnic': is_cnic,
                    'confidence': 'medium',
                    'reasoning': content[:100]  # First 100 chars as reasoning
                }
        except json.JSONDecodeError:
            # If JSON parsing fails, do basic text analysis
            is_cnic = 'yes' in content.lower() or 'true' in content.lower()
            return {
                'is_cnic': is_cnic,
                'confidence': 'low',
                'reasoning': content
            }
            
    except Exception as e:
        return {
            'is_cnic': False,
            'confidence': 'error',
            'reasoning': f'Error processing image: {str(e)}'
        }

@app.post("/detect-cnic/")
async def detect_cnic(file: UploadFile = File(...)):
    """Detect if uploaded image is a CNIC"""
    
    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
        temp_filename = temp_file.name
        
        # Save uploaded file
        contents = await file.read()
        temp_file.write(contents)
    
    try:
        # Analyze with VLM
        result = analyze_with_vlm(temp_filename)
        
        # Add metadata
        result['filename'] = file.filename
        result['file_size'] = len(contents)
        
        return JSONResponse(content=result)
        
    finally:
        # Clean up temp file
        if os.path.exists(temp_filename):
            os.unlink(temp_filename)

# Enhanced version with multiple model voting
@app.post("/detect-cnic-enhanced/")
async def detect_cnic_enhanced(file: UploadFile = File(...)):
    """Enhanced detection using multiple models"""
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
        temp_filename = temp_file.name
        contents = await file.read()
        temp_file.write(contents)
    
    try:
        # Try different models
        models_to_try = ['bakllava']  # Add moondream if available
        results = []
        
        for model in models_to_try:
            try:
                response = ollama.chat(
                    model=model,
                    messages=[{
                        'role': 'user',
                        'content': CNIC_DETECTION_PROMPT,
                        'images': [temp_filename]
                    }]
                )
                
                content = response['message']['content'].strip()
                # Simple parsing for voting
                is_cnic = 'yes' in content.lower() or 'true' in content.lower()
                results.append(is_cnic)
                
            except:
                continue
        
        # Voting mechanism
        if results:
            final_is_cnic = results.count(True) > len(results) / 2
            confidence = 'high' if len(set(results)) == 1 else 'medium'
        else:
            final_is_cnic = False
            confidence = 'low'
        
        return JSONResponse(content={
            'is_cnic': final_is_cnic,
            'confidence': confidence,
            'model_votes': len(results),
            'filename': file.filename
        })
        
    finally:
        if os.path.exists(temp_filename):
            os.unlink(temp_filename)

@app.get("/models/")
async def list_available_models():
    """List available VLM models"""
    try:
        models = ollama.list()
        vlm_models = [m['name'] for m in models['models'] if any(vlm in m['name'] for vlm in ['llava', 'bakllava', 'moondream'])]
        return {"available_vlm_models": vlm_models}
    except:
        return {"available_vlm_models": ["llava", "bakllava"]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
