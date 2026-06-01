import os
import json
import time
import re
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from openai import OpenAI
from dotenv import load_dotenv

project_root = Path(__file__).parent.parent.parent
load_dotenv(dotenv_path=project_root / ".env", override=True)

# =======================================================
# ⚙️ SỬ DỤNG GROQ API (MIỄN PHÍ, KHÔNG ĐÒI THẺ, NHANH NHẤT)
# =======================================================
# Dán API Key Groq của bạn vào giữa 2 dấu ngoặc kép bên dưới (bắt đầu bằng gsk_...)
API_KEY_CUA_BAN = "gsk_your_groq_api_key_here"

client = OpenAI(
    api_key=API_KEY_CUA_BAN,
    base_url="https://api.groq.com/openai/v1"
)
# Sử dụng Llama 3 70B siêu thông minh của Groq
model_name = "llama-3.1-8b-instant" 
# =======================================================

parquet_path = project_root / "data" / "members" / "Dat" / "multi_source" / "wikipedia_factcheck" / "draft_crawled_data.parquet"
if not parquet_path.exists():
    parquet_path = project_root / "data" / "members" / "Dat" / "multi_source" / "wikipedia_factcheck" / "draft_crawled_data.parquet"

df = pd.read_parquet(parquet_path)

# CHẠY TỪ ĐẦU ĐẾN CUỐI (Tốc độ của Groq cày 250 dòng rất nhanh)
BAT_DAU = 216
KET_THUC = 254
sampled_df = df.iloc[BAT_DAU:KET_THUC]

output_path = project_root / "data" / "members" / "Dat" / "multi_source" / "wikipedia_factcheck" / f"generated_part_{BAT_DAU}_{KET_THUC}.xlsx"
output_path.parent.mkdir(parents=True, exist_ok=True)
context_col = "Context" if "Context" in df.columns else "context"

prompt_template = """Bạn là chuyên gia Fact-Checking.
Context:
{context}

Nhiệm vụ: Tạo 7 đến 10 mẫu kiểm chứng (Toán học, tính toán, so sánh).
CHỈ TRẢ VỀ DUY NHẤT MẢNG JSON. KHÔNG GIẢI THÍCH GÌ THÊM.
Cấu trúc bắt buộc:
[
  {{
      "Statement": "Câu khẳng định",
      "Evidence": "Trích dẫn",
      "labels": 0,
      "Reasoning_Type": "So_sanh_cheo",
      "Evidence_Type": "Table",
      "Reasoning_Steps": "Cách tính"
  }}
]
"""

def truncate_context(text, max_rows=30, max_chars=8000):
    try:
        data = json.loads(text)
        if isinstance(data, list) and len(data) > max_rows:
            return json.dumps(data[:max_rows], ensure_ascii=False)
    except:
        pass
    if len(text) > max_chars:
        return text[:max_chars] + "... [Rút gọn]"
    return text

def parse_robust_json(text):
    text = text.strip()
    match = re.search(r'\[\s*\{.*?\}\s*\]', text, re.DOTALL)
    if match:
        clean = re.sub(r',\s*\}', '}', match.group(0))
        clean = re.sub(r',\s*\]', ']', clean)
        try:
            return json.loads(clean)
        except: pass
    pairs = []
    blocks = re.findall(r'\{\s*"Statement".*?\}', text, re.IGNORECASE | re.DOTALL)
    for block in blocks:
        try:
            block_clean = re.sub(r',\s*\}', '}', block)
            pairs.append(json.loads(block_clean))
        except: continue
    return pairs

results = []
print(f"🚀 Đang nổ máy cày Groq ({model_name})...")

for idx, row in sampled_df.iterrows():
    context_text = str(row[context_col]).strip()
    if not context_text or context_text == "None" or len(context_text) < 100:
        continue
        
    context_text = truncate_context(context_text)
    print(f"⏳ Đang xử lý siêu tốc dòng {idx}...")
    prompt = prompt_template.format(context=context_text)
    
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful data processing assistant. Always output standard JSON format."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )
            raw_text = response.choices[0].message.content
            pairs = parse_robust_json(raw_text)
            
            if pairs:
                for pair in pairs:
                    results.append({
                        "Statement": pair.get("Statement", ""),
                        "Context": context_text,
                        "Evidence": pair.get("Evidence", ""),
                        "Topic": row.get("Topic", "Tổng hợp"),
                        "labels": pair.get("labels", -1),
                        "annotation_id": int(time.time() * 1000) % 100000000,
                        "Reasoning_Type": pair.get("Reasoning_Type", ""),
                        "Evidence_Type": pair.get("Evidence_Type", ""),
                        "Reasoning_Steps": pair.get("Reasoning_Steps", "")
                    })
                print(f"   => ✅ Lụm {len(pairs)} mẫu.")
                break
            else:
                print(f"   ⚠️ Lần {attempt+1}: JSON lỗi, thử lại...")
        except Exception as e:
            print(f"   ❌ Lỗi: {str(e)}")
            time.sleep(3)
            
    # Groq cho phép 30 lần/phút, nên nghỉ 2.5 giây là an toàn tuyệt đối
    time.sleep(2.5) 

if results:
    out_df = pd.DataFrame(results)
    out_df.to_excel(output_path, index=False)
    print(f"\n✨ XONG! Đã lưu {len(out_df)} mẫu vào: {output_path}")