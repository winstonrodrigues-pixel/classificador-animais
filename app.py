import streamlit as st
import numpy as np
from PIL import Image
import joblib

modelo = joblib.load("modelo.pkl")

st.title("Classificador de Animais")

arquivo = st.file_uploader(
    "Escolha uma imagem",
    type=["jpg", "jpeg", "png"]
)

if arquivo:

    imagem = Image.open(arquivo)

    st.image(imagem)

    imagem = imagem.resize((100,100))

    imagem = imagem.convert("RGB")

    imagem = np.array(imagem)

    imagem = imagem.flatten()

    imagem = imagem.reshape(1,-1)

    predicao = modelo.predict(imagem)

    st.success(
        f"Classe prevista: {predicao[0]}"
    )