import torch
from transformers import pipeline, AutoTokenizer
from peft import AutoPeftModelForCausalLM

def main():
    model = AutoPeftModelForCausalLM.from_pretrained("./henglish_lora_model",is_trainable=False, dtype=torch.float16, device_map="auto")

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
    prompt = [
        {
            "role": "system",
            "content": "You are a helpful assistant that translates boring corporate English into casual, friendly Hinglish. Always explain your translation steps inside <think> tags first."
        },
        {
            "role": "user",
            "content": "I need to drop off this call now because I have to join another client presentation."
        }
    ]

    print("Model is generating response...")
    response = pipe(prompt, max_new_tokens=150, temperature=0.7, do_sample= True)
    final_output = response[0]['generated_text'][-1]['content']

    print("Post-processing the output...")
    print(final_output)

if __name__ == "__main__":
    main()

#the output of translation is not too good but 600M parameter model is not expected to perform very well on such a complex task, especially with only 5 epochs of training. To improve the results, we can try increasing the number of training epochs, using a larger model, or fine-tuning on a more specific dataset that closely matches the style and content we want to generate.