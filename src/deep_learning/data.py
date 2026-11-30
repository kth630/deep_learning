from PIL import Image
import os

input_folder = "images"
output_folder = "resized images"

os.makedirs(output_folder, exist_ok = True)
files = os.listdir(input_folder)

for file_name in files:
    img = Image.open(input_folder + "/" + file_name)
    resized = img.resize((32,32), Image.Resampling.LANCZOS)
    resized.save(output_folder + "/" + file_name)

# 리사이즈 완료
