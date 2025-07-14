"""RAG Prototype - Voice-to-Text Utilities

This module provides functionality for capturing audio from the microphone
and converting it to text using speech recognition.

Author: RAG Prototype Team
Date: 2024
"""

import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import speech_recognition as sr
import queue
import threading
import numpy as np
import logging
import os
import tempfile

import torch
import warnings

torch.classes.__path__ = []

# Optional Text-to-Speech import
try:
    from google.cloud import texttospeech
    TTS_AVAILABLE = True
except ImportError:
    logging.warning("Google Cloud Text-to-Speech not available. Text-to-speech features will be disabled.")
    TTS_AVAILABLE = False
    texttospeech = None

# Suppress torch.classes error and warnings
try:
    
    # Suppress specific torch warnings
    warnings.filterwarnings("ignore", message=".*torch.classes.*")
    warnings.filterwarnings("ignore", message=".*__path__._path.*")
    
    # Prevent torch from trying to access __path__._path
    if hasattr(torch, 'classes') and hasattr(torch.classes, '__path__'):
        if hasattr(torch.classes.__path__, '_path'):
            delattr(torch.classes.__path__, '_path')
            
except Exception as e:
    # Silently ignore torch-related errors during import
    pass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for audio processing
audio_queue = queue.Queue()
text_queue = queue.Queue()
stop_audio_processing = threading.Event()
audio_buffer = bytearray()  # Global buffer for audio data

# Initialize voice recognition state
def initialize_voice_state():
    """Initialize voice recognition state in session if not already present"""
    if 'voice_active' not in st.session_state:
        st.session_state.voice_active = False
    if 'voice_text' not in st.session_state:
        st.session_state.voice_text = ""
    if 'voice_error' not in st.session_state:
        st.session_state.voice_error = None
    if 'voice_expander_open' not in st.session_state:
        st.session_state.voice_expander_open = False

def speech_to_text_processor():
    """
    Background thread function that processes audio chunks from the queue
    and converts them to text using speech recognition.
    """
    recognizer = sr.Recognizer()
    # Adjust recognition parameters for better results
    recognizer.energy_threshold = 300  # Increase sensitivity
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 0.8  # Shorter pause detection
    
    # Buffer to accumulate audio data
    audio_buffer = bytearray()
    last_process_time = 0
    
    while not stop_audio_processing.is_set():
        try:
            if not audio_queue.empty():
                audio_data = audio_queue.get()
                
                # Append to buffer
                audio_buffer.extend(audio_data.tobytes())
                
                # Process accumulated audio every 2 seconds
                current_time = threading.Event().wait(0)
                if current_time - last_process_time >= 2 or len(audio_buffer) > 32000:  # ~2 seconds at 16kHz
                    # Convert buffer to AudioData object
                    audio = sr.AudioData(
                        bytes(audio_buffer),
                        sample_rate=16000,
                        sample_width=2  # 16-bit audio
                    )
                    
                    try:
                        # Use Google's speech recognition
                        text = recognizer.recognize_google(audio)
                        if text:
                            text_queue.put(text)
                            logger.info(f"Recognized: {text}")
                    except sr.UnknownValueError:
                        logger.info("Speech Recognition could not understand audio")
                    except sr.RequestError as e:
                        logger.error(f"Could not request results from Speech Recognition service; {e}")
                    
                    # Reset buffer and update time
                    audio_buffer = bytearray()
                    last_process_time = current_time
                
                audio_queue.task_done()
            else:
                # Sleep briefly to prevent CPU hogging
                threading.Event().wait(0.1)
        except Exception as e:
            logger.error(f"Error in speech processing thread: {e}")
            # Reset buffer on error
            audio_buffer = bytearray()

def audio_frame_callback(frame):
    """
    Callback function for processing audio frames from WebRTC.
    """
    try:
        # Convert the frame to numpy array
        sound_data = frame.to_ndarray()
        
        # Ensure the audio data is in the correct format (16-bit PCM)
        if sound_data.dtype != np.int16:
            sound_data = (sound_data * 32767).astype(np.int16)
        
        # Verify we have valid audio data
        if sound_data.size == 0:
            logger.warning("Received empty audio frame")
            return frame
            
        # Check if audio data contains actual sound (not just silence)
        if np.abs(sound_data).mean() < 10:  # Very low volume threshold
            logger.debug("Audio frame contains mostly silence")
        else:
            logger.debug(f"Audio frame contains sound: mean amplitude={np.abs(sound_data).mean()}")
        
        # Add to the queue for processing
        audio_queue.put(sound_data)
        
        # Log that we received audio data
        logger.debug(f"Received audio frame: shape={sound_data.shape}, dtype={sound_data.dtype}")
        
        return frame
    except Exception as e:
        logger.error(f"Error in audio frame callback: {e}")
        # Try to provide more diagnostic information
        if frame is None:
            logger.error("Received None frame from WebRTC")
        return frame

def get_optimized_webrtc_config():
    """
    Get optimized WebRTC configuration with fallback options
    """
    # Basic configuration with multiple STUN servers for better connectivity
    config = {
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": ["stun:stun1.l.google.com:19302"]},
            {"urls": ["stun:stun2.l.google.com:19302"]}
        ],
        "iceCandidatePoolSize": 10,
        "bundlePolicy": "max-bundle"
    }
    
    # Add additional configuration for better compatibility
    try:
        # These settings can help with local network connectivity
        config["iceTransportPolicy"] = "all"
        config["rtcpMuxPolicy"] = "require"
    except Exception as e:
        logger.warning(f"Could not set additional WebRTC config: {e}")
    
    return config

def create_accessible_voice_ui():
    """
    Create an accessible voice UI with keyboard shortcuts
    """
    st.markdown("""
    <style>
    .voice-button {
        font-size: 1.5rem;
        padding: 0.5rem;
        border-radius: 50%;
        background-color: #f63366;
        color: white;
        border: none;
        cursor: pointer;
        transition: background-color 0.3s;
    }
    .voice-button:hover {
        background-color: #d62f5e;
    }
    .voice-button:focus {
        outline: 3px solid #f63366;
        outline-offset: 2px;
    }
    .voice-instructions {
        margin-top: 0.5rem;
        font-size: 0.8rem;
        color: #666;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Create accessible button with keyboard shortcut
    voice_button_html = """
    <button class="voice-button" title="Start voice input (Alt+V)" accesskey="v">🎤</button>
    <div class="voice-instructions" aria-live="polite">Press Alt+V to activate voice input</div>
    """
    
    # Check if button was clicked
    if st.markdown(voice_button_html, unsafe_allow_html=True):
        st.session_state.voice_expander_open = not st.session_state.voice_expander_open

def create_persistent_voice_ui():
    """
    Create a persistent voice input interface that stays expanded when toggled.
    Returns a boolean indicating if the voice UI should be expanded.
    """
    # Initialize voice state if not already done
    initialize_voice_state()
    
    # Add accessible styling
    create_accessible_voice_ui()
    
    # Use session state to track expander state
    if st.button("🎤 Toggle Voice Input", key="toggle_voice_ui", help="Press Alt+V for keyboard shortcut"):
        st.session_state.voice_expander_open = not st.session_state.voice_expander_open
        # Reset error state when toggling
        st.session_state.voice_error = None
    
    # Add instructions for screen readers
    if not st.session_state.voice_expander_open:
        st.markdown("<p aria-live='polite'>Click the microphone button or press Alt+V to start voice input</p>", unsafe_allow_html=True)
    
    # Return whether the expander should be open, not the expander itself
    return st.session_state.voice_expander_open

def start_speech_recognition():
    """
    Start the speech recognition process.
    Returns a WebRTC streamer object.
    """
    # Initialize voice state
    initialize_voice_state()
    
    # Get UI state but create the expander here
    should_expand = create_persistent_voice_ui()
    
    # Create the expander here instead of inside another function
    voice_ui_container = st.container()
    
    with voice_ui_container:
        # Only show content if expander should be open
        if should_expand:
            # Clear any existing state
            stop_audio_processing.clear()
            reset_audio_buffer()
            
            # Set active state
            st.session_state.voice_active = True
            
            # Start the background processing thread if not already running
            processor_thread = None
            for thread in threading.enumerate():
                if thread.name == "speech_processor" and thread.is_alive():
                    processor_thread = thread
                    break
            
            if not processor_thread:
                processor_thread = threading.Thread(
                    target=speech_to_text_processor,
                    name="speech_processor",
                    daemon=True
                )
                processor_thread.start()
                logger.info("Started speech processor thread")
        
    # Display current status outside the if block to always show status
    display_voice_status()
    
    # Create and return the WebRTC streamer with improved configuration
    # This should be outside the if block so it's always available
    try:
        webrtc_ctx = webrtc_streamer(
            key="speech-to-text",
            mode=WebRtcMode.SENDONLY,
            audio_frame_callback=audio_frame_callback,
            rtc_configuration=get_optimized_webrtc_config(),
            media_stream_constraints={
                "video": False,
                "audio": {
                    "echoCancellation": True,
                    "noiseSuppression": True,
                    "autoGainControl": True,
                    "sampleRate": 16000,  # Explicitly set sample rate
                    "sampleSize": 16      # Explicitly set sample size
                }
            },
            async_processing=True,
        )
        logger.info("WebRTC streamer created successfully")
    except Exception as e:
        logger.error(f"Failed to create WebRTC streamer: {e}")
        st.error(f"Failed to initialize audio capture: {e}")
        webrtc_ctx = None
    
    with voice_ui_container:
        # Handle case where WebRTC failed to initialize
        if webrtc_ctx is None:
            st.error("Failed to initialize audio capture. Please check your microphone permissions and browser settings.")
            st.info("Troubleshooting tips:\n" +
                   "1. Make sure your microphone is connected and working\n" +
                   "2. Allow microphone access in your browser\n" +
                   "3. Try using a different browser (Chrome works best)\n" +
                   "4. Restart the application")
            
            # Add a retry button
            if st.button("Retry Audio Capture", key="retry_audio"):
                st.experimental_rerun()
                
            # Set voice_active to False to prevent further errors
            st.session_state.voice_active = False
        else:
            # Add status message and instructions
            if webrtc_ctx.state.playing:
                st.success("🎤 Listening... Speak now and your speech will be converted to text.")
                
                # Add a button to manually check for recognized text
                check_text_col1, check_text_col2 = st.columns([1, 1])
                with check_text_col1:
                    check_text_button = st.button("Check for recognized text", key="check_text")
                with check_text_col2:
                    stop_button = st.button("Stop Recognition", key="stop_recognition")
                    
                if check_text_button:
                    recognized_text = get_recognized_text()
                    if recognized_text:
                        # Store in session state for app.py to use
                        st.session_state.voice_text = recognized_text
                        st.info(f"Recognized: {recognized_text}")
                        
                        # Add a button to use the recognized text
                        use_text = st.button("Use this text", key="use_text")
                        if use_text:
                            st.experimental_rerun()
                    else:
                        st.warning("No speech detected yet. Please speak clearly or try again.")
                        
                if stop_button:
                    stop_speech_recognition()
                    st.session_state.voice_active = False
                    st.experimental_rerun()
            else:
                # If WebRTC is not playing but should be active, show error
                if st.session_state.voice_active and not webrtc_ctx.state.playing:
                    handle_voice_error("Failed to start audio capture. Please check your microphone permissions.")
                    st.session_state.voice_active = False
                    
                    # Add a retry button
                    if st.button("Retry Audio Capture", key="retry_audio"):
                        st.experimental_rerun()
    
    return webrtc_ctx

def stop_speech_recognition():
    """
    Stop the speech recognition process.
    """
    # Signal the processing thread to stop
    stop_audio_processing.set()
    logger.info("Stopping speech recognition...")
    
    # Process any remaining audio before stopping
    recognized_text = get_recognized_text()
    if recognized_text and 'voice_text' in st.session_state:
        st.session_state.voice_text = recognized_text
        logger.info(f"Final recognized text: {recognized_text}")
    
    # Reset audio buffer
    reset_audio_buffer()
    
    # Update state
    if 'voice_active' in st.session_state:
        st.session_state.voice_active = False
        
    logger.info("Speech recognition stopped successfully")

def cleanup_voice_resources():
    """
    Clean up all voice recognition resources
    """
    # Stop processing
    stop_speech_recognition()
    
    # Reset state
    if 'voice_active' in st.session_state:
        st.session_state.voice_active = False
    if 'voice_error' in st.session_state:
        st.session_state.voice_error = None
    if 'voice_text' in st.session_state:
        st.session_state.voice_text = ""
    
    # Log cleanup
    logger.info("Voice recognition resources cleaned up")

def get_voice_input_for_app():
    """
    Get voice input in a format ready for app.py to use
    """
    # Check if we have recognized text
    text = get_recognized_text()
    
    if text and text.strip():
        # Store in session state and return
        if 'voice_text' in st.session_state:
            st.session_state.voice_text = text
        return text
    return None

def handle_voice_error(error_message):
    """
    Handle and display voice recognition errors
    """
    if 'voice_error' in st.session_state:
        st.session_state.voice_error = error_message
    logger.error(f"Voice recognition error: {error_message}")
    return None

def display_voice_status():
    """
    Display current voice recognition status
    """
    if 'voice_active' in st.session_state and st.session_state.voice_active:
        st.success("🎤 Voice recognition is active. Speak clearly...")
    if 'voice_error' in st.session_state and st.session_state.voice_error:
        st.error(f"Error: {st.session_state.voice_error}")
        # Clear error after displaying
        st.session_state.voice_error = None

def get_recognized_text():
    """
    Get the latest recognized text from the queue.
    Returns None if no text is available.
    """
    recognized_text = None
    
    # Get all available text from the queue and concatenate
    all_text = []
    while not text_queue.empty():
        text = text_queue.get()
        all_text.append(text)
        text_queue.task_done()
    
    if all_text:
        recognized_text = " ".join(all_text)
        logger.info(f"Retrieved recognized text: {recognized_text}")
    
    return recognized_text

def is_speech_recognition_active():
    """
    Check if speech recognition is currently active.
    Returns True if active, False otherwise.
    """
    return not stop_audio_processing.is_set() and any(thread.name == "speech_processor" and thread.is_alive() 
                                                    for thread in threading.enumerate())

def reset_audio_buffer():
    """
    Reset the audio buffer and processing state
    """
    global audio_buffer
    audio_buffer = bytearray()
    
    # Clear queues
    while not audio_queue.empty():
        audio_queue.get()
        audio_queue.task_done()
    
    while not text_queue.empty():
        text_queue.get()
        text_queue.task_done()

def synthesize_speech(text: str) -> str:
    """
    Synthesizes speech from the input text and saves it to a temporary file.
    This function requires Google Cloud Text-to-Speech credentials to be configured.

    Args:
        text (str): The text to synthesize.

    Returns:
        str: The file path of the generated MP3 file, or an empty string if failed.
    """
    # Check if Text-to-Speech is available
    if not TTS_AVAILABLE:
        logger.warning("Google Cloud Text-to-Speech is not available. Install with: pip install google-cloud-texttospeech")
        return ""

    # Check for Google Cloud credentials
    if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        logger.warning("Google Cloud credentials not found. Set the GOOGLE_APPLICATION_CREDENTIALS environment variable.")
        return ""
    
    try:
        # Initialize the Text-to-Speech client
        client = texttospeech.TextToSpeechClient()

        # Set the text input to be synthesized
        synthesis_input = texttospeech.SynthesisInput(text=text)

        # Build the voice request
        voice = texttospeech.VoiceSelectionParams(
            language_code="en-US",
            name="en-US-Wavenet-D"
        )

        # Select the type of audio file to be returned
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3
        )

        # Perform the text-to-speech request
        response = client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )

        # Create a temporary directory if it doesn't exist
        temp_dir = os.path.join(os.getcwd(), "temp")
        os.makedirs(temp_dir, exist_ok=True)

        # Save the audio content to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, dir=temp_dir, suffix=".mp3") as out:
            out.write(response.audio_content)
            logger.info(f'Audio content written to file "{out.name}"')
            return out.name

    except Exception as e:
        logger.error(f"Error during speech synthesis: {e}")
        # Provide guidance on setting up credentials if the error is related to authentication
        if "Could not automatically determine credentials" in str(e):
            logger.warning("Google Cloud authentication failed. Please configure your credentials.")
            logger.info("For more information, see: https://cloud.google.com/docs/authentication/external/set-up-adc")
        return ""