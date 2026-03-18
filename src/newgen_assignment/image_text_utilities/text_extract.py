from PIL import Image, ImageOps
import pytesseract

def extract_text_from_block(image, block):
    """
        Function to extract text from image.
    """
    pytesseract.pytesseract.tesseract_cmd = \
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"

    img = image

    x1, y1, x2, y2 = map(int, block.coordinates)

    segment_array = image[y1:y2, x1:x2]

    segment = Image.fromarray(segment_array)

    new_size = tuple(2 * x for x in segment.size)

    img = segment.resize(new_size, Image.Resampling.LANCZOS)

    img = img.convert('L')

    custom_config = r'--oem 3 --psm 1'

    text = pytesseract.image_to_string(img, config=custom_config)

    return text


# import pytesseract
# import cv2
# import easyocr

# def extract_text_from_block(image, block):
#     """
#         Function to extract text from image.
#     """
#     pytesseract.pytesseract.tesseract_cmd = \
#     r"C:\Program Files\Tesseract-OCR\tesseract.exe"

#     reader = easyocr.Reader(['en'], gpu=True)

#     x1, y1, x2, y2 = map(int, block.coordinates)
#     segment = image[y1:y2, x1:x2]

#     gray = cv2.cvtColor(segment, cv2.COLOR_BGR2GRAY)

#     results = reader.readtext(gray, detail=0)

#     text = " ".join(results)

#     text = text.replace("\n", " ")

#     text = " ".join(text.split())
    
#     return text
