import os
import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from io import BytesIO
from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VISION AI",
    page_icon="👁️",
    layout="wide"
)


# ==========================================
# 2. LOAD CSS - DARK PURPLE THEME
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #050509,
        #100b20,
        #080d1c
    ) !important;
    color: white !important;
}

/* Header */
[data-testid="stHeader"] {
    background: transparent !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0b0914 !important;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

/* Headings */
h1, h2, h3, h4, p, label {
    color: white !important;
}

/* Main title */
.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: 900;
    background: linear-gradient(
        90deg,
        #c084fc,
        #38bdf8
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #c4b5fd !important;
    font-size: 17px;
}

/* Buttons */
.stButton button {
    background: linear-gradient(
        90deg,
        #7c3aed,
        #2563eb
    ) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: bold;
    padding: 10px 20px;
}

.stButton button:hover {
    box-shadow: 0 0 15px #7c3aed;
}

/* Image uploader */
[data-testid="stFileUploader"] {
    background: #171421 !important;
    border: 1px dashed #a855f7 !important;
    border-radius: 15px !important;
    padding: 15px !important;
}

[data-testid="stFileUploader"] section {
    background: #171421 !important;
    color: white !important;
}

[data-testid="stFileUploader"] section * {
    color: white !important;
}

/* Chat input */
div[data-testid="stChatInput"] {
    background: #090711 !important;
    border: 2px solid #a855f7 !important;
    border-radius: 15px !important;
    padding: 5px !important;
}

div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] div[data-baseweb="textarea"],
div[data-testid="stChatInput"] div[data-baseweb="base-input"] {
    background: #090711 !important;
    border: none !important;
    box-shadow: none !important;
}

div[data-testid="stChatInput"] textarea {
    background: #090711 !important;
    color: white !important;
    -webkit-text-fill-color: white !important;
    caret-color: white !important;
    font-size: 16px !important;
}

div[data-testid="stChatInput"] textarea::placeholder {
    color: #c4b5fd !important;
    -webkit-text-fill-color: #c4b5fd !important;
    opacity: 1 !important;
}

div[data-testid="stChatInput"] button {
    background: #7c3aed !important;
    color: white !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #171421 !important;
    border: 1px solid #7040a8 !important;
    border-radius: 14px !important;
}

[data-testid="stChatMessage"] p {
    color: white !important;
}

/* Prediction cards */
.prediction-card {
    background: #171421;
    border: 1px solid #7040a8;
    padding: 15px;
    border-radius: 12px;
    margin: 8px 0;
    color: white;
}

/* Dividers */
hr {
    border-color: #7040a8 !important;
}

/* Footer */
footer {
    visibility: hidden;
}
/* Make chatbot answers bright white */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] div,
.stMarkdown,
.stMarkdown p,
.stMarkdown span,
.stMarkdown li {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Keep chatbot answer panel dark */
[data-testid="stChatMessage"] {
    background-color: #100D1C !important;
    color: #FFFFFF !important;
}

/* Make headings bright white */
[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {
    color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. GEMINI API CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-3.8-flash"


# ==========================================
# 4. LOAD IMAGE RECOGNITION MODEL
# ==========================================

@st.cache_resource
def load_image_model():

    model = tf.keras.applications.MobileNetV2(
        weights="imagenet"
    )

    return model


# ==========================================
# 5. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "recognition_results" not in st.session_state:
    st.session_state.recognition_results = None


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 👁️ VISION AI")

    st.write("Image Recognition + Smart Chatbot")

    st.divider()

    st.markdown("### Technologies")

    st.write("🧠 MobileNetV2")
    st.write("🤖 Google Gemini")
    st.write("🐍 Python")
    st.write("🌐 Streamlit")

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.caption("AI Capstone Project")


# ==========================================
# 7. MAIN HEADING
# ==========================================

st.markdown(
    '<div class="main-title">VISION AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Explore Images • Recognise Objects • Ask AI'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# 8. IMAGE UPLOAD
# ==========================================

st.markdown("### 📸 Upload Your Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

image = None
image_bytes = None

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    image = Image.open(
        BytesIO(image_bytes)
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        width=350
    )

    if st.button(
        "🔍 Recognise Image",
        use_container_width=True
    ):

        with st.spinner("AI is analysing your image..."):

            try:

                model = load_image_model()

                resized_image = image.resize((224, 224))

                image_array = np.array(resized_image)

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                image_array = (
                    tf.keras.applications
                    .mobilenet_v2
                    .preprocess_input(image_array)
                )

                predictions = model.predict(
                    image_array,
                    verbose=0
                )

                decoded = (
                    tf.keras.applications
                    .mobilenet_v2
                    .decode_predictions(
                        predictions,
                        top=3
                    )[0]
                )

                st.session_state.recognition_results = [
                    {
                        "label": item[1].replace("_", " "),
                        "confidence": float(item[2]) * 100
                    }
                    for item in decoded
                ]

            except Exception as e:

                st.error(
                    f"Image recognition error: {e}"
                )


# ==========================================
# 9. DISPLAY IMAGE PREDICTIONS
# ==========================================

if st.session_state.recognition_results:

    st.markdown("### 🎯 Image Recognition Results")

    for index, result in enumerate(
        st.session_state.recognition_results,
        start=1
    ):

        st.markdown(
            f"""
            <div class="prediction-card">
                <b>#{index} {result['label'].title()}</b>
                <p>Confidence: {result['confidence']:.2f}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(
            min(result["confidence"] / 100, 1.0)
        )


st.divider()


# ==========================================
# 10. CHATBOT
# ==========================================

st.markdown("### 💬 Ask VISION AI")

st.caption(
    "Ask questions about your uploaded image "
    "or ask general questions."
)


# Display previous chat messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# Get user's question

question = st.chat_input(
    "Type your question here..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)


    with st.chat_message("assistant"):

        if not API_KEY:

            answer = (
                "Gemini API key not found. "
                "Please check your .env file."
            )

        else:

            try:

                # Create Gemini client

                client = genai.Client(
                    api_key=API_KEY
                )

                # Assistant instructions

                prompt = """
                You are VISION AI, a friendly and helpful AI assistant.

                You can answer general questions.

                You can also answer questions about uploaded images.

                Use the image and image recognition results
                when answering image-related questions.

                Explain answers in simple and clear English.
                """

                # Prepare conversation history

                contents = []

                for msg in st.session_state.messages[:-1]:

                    role = (
                        "user"
                        if msg["role"] == "user"
                        else "model"
                    )

                    contents.append(
                        types.Content(
                            role=role,
                            parts=[
                                types.Part(
                                    text=msg["content"]
                                )
                            ]
                        )
                    )

                # Prepare current question

                current_parts = [
                    types.Part(
                        text=prompt + "\nUser question: " + question
                    )
                ]

                # Add image recognition results

                if st.session_state.recognition_results:

                    current_parts.append(
                        types.Part(
                            text=(
                                "Image recognition results: "
                                + str(
                                    st.session_state.recognition_results
                                )
                            )
                        )
                    )

                # Add uploaded image

                if uploaded_file is not None:

                    current_parts.append(
                        types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=uploaded_file.type or "image/jpeg"
                        )
                    )

                # Add current user message

                contents.append(
                    types.Content(
                        role="user",
                        parts=current_parts
                    )
                )

                # Generate chatbot response

                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=contents
                )

                answer = (
                    response.text
                    or "Sorry, no answer was generated."
                )

            except Exception as e:

                answer = (
                    "Sorry, something went wrong.\n\n"
                    "Error details: " + str(e)
                )

        st.markdown(answer)

    # Save assistant response

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#c4b5fd;
        padding:15px;
    ">
        ✨ VISION AI | Image Recognition + Smart Chatbot
        <br>
        Powered by Python, MobileNetV2 and Google Gemini
    </div>
    """,
    unsafe_allow_html=True
)