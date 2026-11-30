from PIL import image
import os

input_forder = "images"
output_forder = "resized images"

os.makedirs(output_forder, exist_ok = True)
files = os.listdir(input_forder)

for file_name in files:
    img = image.open(input_forder + "/" + file_name)
    resized = img.resize((32,32), image.Resampling.LANCZOS)
    resized.save(output_forder + "/" + file_name)

# 리사이즈 완료