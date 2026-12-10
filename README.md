# image-chatbot-capstone
**AI-Based image Recognition and Smart Chatbot**

VISION AI – Image Recognition and Smart Chatbot

1. Project Overview

VISION AI is an AI-powered application that combines image recognition and an intelligent chatbot. It allows users to upload images, identify objects in them, and ask questions through a chatbot.

2. Objectives

- To identify objects in uploaded images.
- To provide intelligent answers using an AI chatbot.
- To combine image recognition and conversational AI in one application.
- To develop a simple and user-friendly interface.

3. Technologies Used

- Python
- Streamlit
- TensorFlow
- MobileNetV2
- Google Gemini API
- NumPy
- Pillow
- Python Dotenv

4. Main Features

1. Image Upload – Users can upload images.
2. Image Recognition – Identifies objects using MobileNetV2.
3. Top-3 Predictions – Displays the three most likely image classifications.
4. Smart Chatbot – Answers general questions.
5. Image-Based Questions – Users can ask questions related to uploaded images.
6. Clear Chat – Allows users to clear the conversation.

5. System Requirements

- Python 3
- Internet connection
- GitHub Codespaces or a computer with Python installed
- Required Python libraries

6. Installation

Install the required libraries:

pip install -r requirements.txt

7. API Configuration

Create a ".env" file in the project folder and add your Gemini API key:

GEMINI_API_KEY=your_api_key_here

Do not upload your ".env" file or share your API key publicly.

8. How to Run

Run the application using:

streamlit run app.py

9. Applications

- Educational image identification
- Basic object recognition
- AI-powered question answering
- Interactive learning applications

10. Conclusion

VISION AI demonstrates the integration of image recognition and conversational artificial intelligence in a single application. It provides an interactive platform for identifying images and answering user questions.
