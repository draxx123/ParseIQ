import os
import urllib.request
import layoutparser as lp
import cv2

def model_download():
    model_dir = "publaynet_model"
    os.makedirs(model_dir, exist_ok=True)

    config_path = os.path.join(model_dir, "config.yml")
    model_path = os.path.join(model_dir, "model_final.pth")

    config_url = "https://huggingface.co/layoutparser/detectron2/resolve/main/PubLayNet/faster_rcnn_R_50_FPN_3x/config.yml"
    model_url = "https://huggingface.co/layoutparser/detectron2/resolve/main/PubLayNet/faster_rcnn_R_50_FPN_3x/model_final.pth"

    opener = urllib.request.build_opener()
    opener.addheaders = [('User-agent', 'Mozilla/5.0')]
    urllib.request.install_opener(opener)

    if not os.path.exists(config_path):
        print("Downloading config.yml from Hugging Face...")
        urllib.request.urlretrieve(config_url, config_path)

    if not os.path.exists(model_path):
        print("Downloading model weights (330MB, this might take a minute)...")
        urllib.request.urlretrieve(model_url, model_path)

    print("Downloads complete! Loading model...")

    model = lp.Detectron2LayoutModel(
        config_path=config_path, 
        model_path=model_path,
        extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.9],
            label_map={0:"text", 1:"title", 2:"list", 3:"table", 4:"figure"}
    )

    print("Model loaded successfully!")

    return model


def detect_layout(image_path,model):
    
    image = cv2.imread(image_path)
    
    layout = model.detect(image)
    
    return layout, image