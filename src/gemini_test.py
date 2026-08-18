import os

from dotenv import load_dotenv
from google import genai


# Load variables stored in the project's .env file.
load_dotenv()

# Read the Gemini API key.
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY was not found. "
        "Check that your .env file is in the project folder."
    )

# Create a connection to the Gemini API.
client = genai.Client(api_key=api_key)

# Send a simple test request.
response = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input=(
        "Explain what a null hypothesis is in two simple sentences. "
        "Do not use mathematical notation."
    ),
)

# Print Gemini's response.
print("\nGemini response:\n")
print(response.output_text)