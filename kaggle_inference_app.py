"""Temporary free Kaggle GPU host for PLOTO V7 inference."""
import gradio as gr
import ploto_api as engine

print("Loading PLOTO V7 checkpoint from Hugging Face...")
engine.load_runtime()
print("PLOTO runtime loaded on", engine.DEVICE)


def respond(message: str, conversation_id: str = ""):
    request = engine.ChatRequest(
        message=message,
        conversation_id=conversation_id or None,
        max_new_tokens=96,
    )
    return engine.chat(request)


with gr.Blocks(title="PLOTO AI") as demo:
    gr.Markdown("# PLOTO AI\\nLive inference service")
    message = gr.Textbox(label="Message")
    conversation_id = gr.Textbox(label="Conversation ID (optional)")
    result = gr.JSON(label="PLOTO response")
    submit = gr.Button("Send")
    submit.click(
        fn=respond,
        inputs=[message, conversation_id],
        outputs=result,
        api_name="respond",
        concurrency_limit=1,
    )

demo.queue(default_concurrency_limit=1).launch(
    share=True,
    server_name="0.0.0.0",
    server_port=7860,
    show_error=True,
)
