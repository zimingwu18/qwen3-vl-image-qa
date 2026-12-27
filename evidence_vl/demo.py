import argparse

import gradio as gr
from PIL import ImageDraw

from .core import pixel_box
from .infer import Client, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4b")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    client = Client(args.url, args.model)

    def answer(image, question, strategy):
        if image is None or not question.strip():
            raise gr.Error("请上传图片并输入问题。")
        result = predict(client, image.convert("RGB"), {"question": question.strip()}, strategy)
        marked = image.copy()
        if result["box"]:
            x1, y1, x2, y2 = pixel_box(result["box"], image.size)
            ImageDraw.Draw(marked).rectangle((x1, y1, x2 - 1, y2 - 1), outline="#ff391c", width=4)
        details = {key: value for key, value in result.items() if key != "answer"}
        return result["answer"], marked, details

    demo = gr.Interface(
        fn=answer,
        inputs=[
            gr.Image(type="pil", label="上传图片"),
            gr.Textbox(label="问题"),
            gr.Radio(["low", "high", "always", "adaptive"], value="adaptive", label="推理路径"),
        ],
        outputs=[gr.Textbox(label="回答"), gr.Image(label="证据框"), gr.JSON(label="路由和耗时")],
        title="Qwen3-VL 视觉证据",
        flagging_mode="never",
    )
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
