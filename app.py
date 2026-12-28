"""PLOTO V7 Gradio entrypoint for Hugging Face ZeroGPU."""
import gradio as gr
import spaces

import ploto_api as engine

# ZeroGPU requires the model to be placed on the emulated CUDA device at startup.
engine.load_runtime()


@spaces.GPU(duration=120)
def respond(message: str, conversation_id: str = ""):
    request = engine.ChatRequest(
        message=message,
        conversation_id=conversation_id or None,
        max_new_tokens=96,
    )
    return engine.chat(request)


with gr.Blocks(title="PLOTO AI") as demo:
    message = gr.Textbox(label="message", visible=False)
    conversation_id = gr.Textbox(label="conversation_id", visible=False)
    result = gr.JSON(label="result", visible=False)
    submit = gr.Button("Send", visible=False)
    submit.click(
        fn=respond,
        inputs=[message, conversation_id],
        outputs=result,
        api_name="respond",
        concurrency_limit=1,
    )

demo.queue(default_concurrency_limit=1).launch()
