import pandas as pd
import os
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 設定環境常數
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "customer-service"
# excel 設定
PATH = "./customer_qa"
QUESTION_COL = "常見問題"
ANSWER_COL = "回饋與解說"


def load_excel_qa(excel_path):
    if not os.path.exists(excel_path):
        print(f"錯誤：找不到檔案 '{excel_path}'")
        raise FileNotFoundError(f"請確認檔案路徑是否正確")

    all_documents = []
    excel_file = pd.ExcelFile(excel_path)

    for sheet_name in excel_file.sheet_names:
        print(f"正在載入分頁：{sheet_name}")
        df = pd.read_excel(excel_path, sheet_name=sheet_name)

        question_col = QUESTION_COL
        answer_col = ANSWER_COL
        df = df.dropna(subset=[question_col, answer_col])

        for idx, row in df.iterrows():
            question = str(row[question_col]).strip()
            answer = str(row[answer_col]).strip()

            if not question or question == "nan":
                continue

            content = f"問題：{question}\n回答：{answer}"
            doc = Document(
                page_content=content,
                metadata={
                    "source": f"{sheet_name}",
                    "question": question,
                    "answer": answer,
                    "category": sheet_name,
                },
            )
            all_documents.append(doc)

    print(f"總共載入 {len(all_documents)} 筆問答")
    return all_documents


print("\n" + "=" * 60)
print("初始化客服系統...")
print("=" * 60)

excel_files = [f for f in os.listdir(PATH) if f.endswith(".xlsx")]
if excel_files:
    excel_path = os.path.join(PATH, excel_files[0])
    print(f"找到 Excel 檔案：{excel_path}")
else:
    print("當前資料夾找不到 .xlsx 檔案")
    excel_path = input("請輸入 Excel 檔案的完整路徑：").strip()

embeddings = OllamaEmbeddings(model="bge-m3", base_url="http://localhost:11434")

if os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH):
    print("\n發現已存在的向量資料庫，直接載入...")
    print("如需重新建立，請先刪除 './chroma_db' 資料夾")

else:
    print("\n首次執行，正在建立向量資料庫...")
    print("這個過程可能需要數分鐘，請耐心等候...")

    # 載入並切分文件
    documents = load_excel_qa(excel_path)

    # text_splitter = RecursiveCharacterTextSplitter(
    #     chunk_size=600,
    #     chunk_overlap=150,
    #     length_function=len
    # )
    # doc_splits = text_splitter.split_documents(documents)
    # print(f"切分後共 {len(doc_splits)} 個文本片段")

    # 建立向量資料庫
    vector_store = Chroma.from_documents(
        # documents=doc_splits,
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DB_PATH,
    )
    print("向量資料庫建立並保存完成！")
