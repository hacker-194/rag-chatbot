
"""Simple Gradio UI for Palm Mind AI RAG prototype."""

import os
import mimetypes
from pathlib import Path

import gradio as gr
import httpx
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

TIMEOUT = httpx.Timeout(1800.0, connect=10.0)


def check_health():
    try:
        response = httpx.get(
            f"{API_BASE_URL}/health",
            timeout=15
        )
        response.raise_for_status()
        return f"🟢 Backend connected: {response.json()}"

    except httpx.HTTPError as exc:
        return f"🔴 Backend unavailable: {exc}"


def upload_document(file, strategy, chunk_size, overlap):

    if not file:
        return "Please upload a PDF or TXT file.", None

    path = Path(file)

    if path.suffix.lower() not in [".pdf", ".txt"]:
        return "Only PDF and TXT files are supported.", None

    if overlap >= chunk_size:
        return "Overlap must be smaller than chunk size.", None

    try:
        content_type = (
            mimetypes.guess_type(path.name)[0]
            or "application/octet-stream"
        )

        with path.open("rb") as f:
            response = httpx.post(
                f"{API_BASE_URL}/api/v1/documents/upload",
                files={
                    "file": (path.name, f, content_type)
                },
                data={
                    "chunking_strategy": strategy,
                    "chunk_size": str(int(chunk_size)),
                    "chunk_overlap": str(int(overlap)),
                },
                timeout=TIMEOUT,
            )

        response.raise_for_status()
        result = response.json()

        message = (
            f"✅ Document processed successfully!\n\n"
            f"**Filename:** {result.get('filename', path.name)}\n\n"
            f"**Chunks created:** {result.get('chunk_count', 'Unknown')}"
        )

        return message, result

    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get(
                "detail", exc.response.text
            )
        except ValueError:
            detail = exc.response.text

        return f"❌ API Error: {detail}", None

    except httpx.TimeoutException:
        return "⏳ Request timed out. Check backend logs before retrying.", None

    except httpx.HTTPError as exc:
        return f"❌ Connection error: {exc}", None

    except (OSError, ValueError) as exc:
        return f"❌ Error: {exc}", None


with gr.Blocks(title="Palm Mind AI - RAG Prototype") as demo:

    gr.Markdown(
        """
        # Palm Mind AI - RAG Prototype

        Document ingestion and chunking interface.
        """
    )

    with gr.Row():
        health_button = gr.Button("Check Backend")
        health_status = gr.Textbox(
            label="Backend Status",
            interactive=False
        )

    gr.Markdown("## Document Ingestion")

    file_input = gr.File(
        label="Upload PDF or TXT",
        file_types=[".pdf", ".txt"],
        type="filepath"
    )

    strategy = gr.Radio(
        choices=["fixed_size", "recursive"],
        value="recursive",
        label="Chunking Strategy"
    )

    with gr.Row():
        chunk_size = gr.Slider(
            minimum=100,
            maximum=3000,
            value=800,
            step=100,
            label="Chunk Size"
        )

        overlap = gr.Slider(
            minimum=0,
            maximum=1000,
            value=150,
            step=50,
            label="Chunk Overlap"
        )

    upload_button = gr.Button(
        "Process Document",
        variant="primary"
    )

    result = gr.Markdown(label="Processing Result")

    api_response = gr.JSON(label="API Response")

    health_button.click(
        fn=check_health,
        outputs=health_status
    )

    upload_button.click(
        fn=upload_document,
        inputs=[
            file_input,
            strategy,
            chunk_size,
            overlap
        ],
        outputs=[
            result,
            api_response
        ]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860
    )
