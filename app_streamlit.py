# app_streamlit.py
import streamlit as st
from PIL import Image
import os
import tempfile
import subprocess
import sys 

st.title("Style Transfer Art Generator — Simple")

st.markdown("Upload gambar konten dan gaya, lalu tekan Run. (Proses bisa lama tergantung ukuran dan steps)")

content_file = st.file_uploader("Content image", type=["jpg","jpeg","png"])
style_file = st.file_uploader("Style image", type=["jpg","jpeg","png"])
steps = st.slider("Optimization steps", 100, 1000, 300, step=50)
imsize = st.selectbox("Image size (px)", [256, 384, 512, 640], index=2)


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

if st.button("Run Style Transfer") and content_file and style_file:
    with st.spinner("Running style transfer... this may take several minutes"):
        # save temp files
        tmpdir = tempfile.mkdtemp()
        content_path = os.path.join(tmpdir, "content.jpg")
        style_path = os.path.join(tmpdir, "style.jpg")
        out_path = os.path.join(tmpdir, "out.jpg")
        
        with open(content_path, "wb") as f:
            f.write(content_file.getbuffer())
        with open(style_path, "wb") as f:
            f.write(style_file.getbuffer())

        
        cmd = [
            'python', "style_transfer.py",
            "--content", content_path,
            "--style", style_path,
            "--output", out_path,
            "--steps", str(steps),
            "--imsize", str(imsize)
        ]
        
        try:
            
            subprocess.check_call(cmd, cwd=PROJECT_DIR)
            
            result = Image.open(out_path)
            st.image(result, caption="Result", use_column_width=True)
            st.success("Done!")
            
        except subprocess.CalledProcessError as e:
            
            st.error(f"Style transfer failed. Periksa terminal VS Code untuk detail error.")
            