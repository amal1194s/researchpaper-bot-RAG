import os
import urllib.request
import time

PAPERS = {
    "attention_is_all_you_need.pdf": {
        "url": "https://arxiv.org/pdf/1706.03762.pdf",
        "title": "Attention Is All You Need",
        "arxiv_id": "1706.03762"
    },
    "gpt3_few_shot.pdf": {
        "url": "https://arxiv.org/pdf/2005.14165.pdf",
        "title": "Language Models are Few-Shot Learners",
        "arxiv_id": "2005.14165"
    },
    "rag_lewis.pdf": {
        "url": "https://arxiv.org/pdf/2005.11401.pdf",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "arxiv_id": "2005.11401"
    },
    "lora.pdf": {
        "url": "https://arxiv.org/pdf/2106.09685.pdf",
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "arxiv_id": "2106.09685"
    },
    "chain_of_thought.pdf": {
        "url": "https://arxiv.org/pdf/2201.11903.pdf",
        "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "arxiv_id": "2201.11903"
    },
    "instruct_gpt.pdf": {
        "url": "https://arxiv.org/pdf/2203.02155.pdf",
        "title": "Training Language Models to Follow Instructions with Human Feedback",
        "arxiv_id": "2203.02155"
    },
    "rlhf_christiano.pdf": {
        "url": "https://arxiv.org/pdf/1706.03741.pdf",
        "title": "Deep Reinforcement Learning from Human Preferences",
        "arxiv_id": "1706.03741"
    },
    "qlora.pdf": {
        "url": "https://arxiv.org/pdf/2305.14314.pdf",
        "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
        "arxiv_id": "2305.14314"
    }
}

def download_all_papers(output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    
    print(f"Checking dataset directory '{output_dir}'...")
    downloaded = 0
    for filename, info in PAPERS.items():
        filepath = os.path.join(output_dir, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 10000:
            print(f" [EXISTS] {filename} ({info['title']})")
        else:
            print(f" [DOWNLOADING] {filename} from {info['url']}...")
            try:
                req = urllib.request.Request(info['url'], headers=headers)
                with urllib.request.urlopen(req) as response, open(filepath, 'wb') as out_file:
                    out_file.write(response.read())
                print(f" [SUCCESS] Downloaded {filename} ({os.path.getsize(filepath)} bytes)")
                downloaded += 1
                time.sleep(1) # respectful rate limiting
            except Exception as e:
                print(f" [ERROR] Failed to download {filename}: {e}")
    
    print(f"\nDataset download complete. Total papers in '{output_dir}': {len(os.listdir(output_dir))}")

if __name__ == "__main__":
    download_all_papers()
