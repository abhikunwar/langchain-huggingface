from transformers import AutoTokenizer, AutoModelForCausalLM

LOCAL_MODEL_PATH = "F:/my_models/tinyllama-1.1b-chat"

# Download and save locally (run this once)
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

tokenizer.save_pretrained(LOCAL_MODEL_PATH)
model.save_pretrained(LOCAL_MODEL_PATH)
print(f"Model saved to {LOCAL_MODEL_PATH}")