
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

st.set_page_config(page_title="Nhãn Thuật Tối Thượng", page_icon="🍥")
st.markdown("<style>.stApp {background-color: #1a1a1a; color: #ff9800;} h1 {color: #ff4500 !important;}</style>", unsafe_allow_html=True)

st.sidebar.title("🍥 Nhẫn Giả: Khanh Xuân")
st.title("👁️ MOBILE-NET V2: PHÂN BIỆT NGƯỜI")

# Load model tối ưu
model = tf.keras.models.load_model("human_model.h5")

img_file = st.camera_input("Quét Chakra đối tượng")
if img_file:
    img = Image.open(img_file).convert('RGB').resize((160, 160))
    x = np.expand_dims(np.array(img)/255.0, axis=0)
    res = model.predict(x)
    
    st.write("---")
    if res[0] > 0.5:
        st.success(f"✅ KẾT QUẢ: ĐÂY LÀ CON NGƯỜI (Độ chính xác cao)")
        st.balloons()
    else:
        st.error("❌ KẾT QUẢ: KHÔNG PHẢI NGƯỜI")
    