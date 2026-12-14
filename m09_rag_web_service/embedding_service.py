import json
import math

from google import genai
from google.genai import types

from config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, EMD_PATH

# 웹페이지에서 입력받은 질문에 과업을 의미하는 task를 붙여서 의도를 명확하게 한다.
def prepare_question_for_embedding(question):
    return f"task: question answering | query: {question}"

# 지식에 담겨있는 문서에서 title과 content만 추출하여 문자열로 만듦
# 실제 서비스에서는 중요한 정보를 선별하여 만드는 방식도 있고,
#  -> 보다 정확할 수 있으나, 선별하지 않은 정보에는 답할 수가 없다.
# 문서 전체를 넣는 것도 방법이다.
#  -> 다양한 질문에 대답을 할 수 있겠으나 정확도가 떨어질 수 있다.
def prepare_document_for_embedding(document):
    title = document.get("title", "none")
    content = document["content"]
    return f"title: {title} | text: {content}"

# 임의의 text(질문, 지식의 문서도 될 수 있음)를 임베딩 벡터로 변환
def create_embedding(client, text):
    result = client.models.embed_content(
        model=EMBEDDING_MODEL_NAME, contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSION)
    )
    embedding = result.embeddings[0].values
    return embedding

# return값에 해당하는 doc_index는
# prepare_document_for_embedding에서 추출한 특정 지식(문서)의 특정 내용과
# 그것을 EMBEDDING_MODEL로 임베딩한 벡터의 정보가 들어가 있다.
def create_document_index(client, docs):
    doc_index = []
    print("\n=== 문서 임베딩 생성 ===")
    for index, doc in enumerate(docs, start=1):
        doc_id = doc["id"]
        title = doc.get("title", "(제목 없음)")
        doc_text = prepare_document_for_embedding(doc)
        print(f"{index}/{len(docs)} {doc_id} / {title}")
        doc_embedding = create_embedding(client, doc_text)
        doc_index.append(
            {"document": doc, "embedding": doc_embedding}
        )
    print("\n=== 문서 임베딩 생성 완료 ===")
    return doc_index

# doc_index를 파일로 저장한다
def save_document_index(doc_index):
    index_data = {
        "embedding_model" : EMBEDDING_MODEL_NAME,
        "embedding_dimension" : EMBEDDING_DIMENSION,
        "item" : doc_index
    }

    with open(EMD_PATH, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False)

    print("임베딩 인덱스를 저장했습니다. ", EMD_PATH)

# 지식을 임베딩 벡터로 표현한 json을 불러오기
def load_saved_index():
    with open(EMD_PATH, "r", encoding="utf-8") as f:
        index_data = json.load(f)
    return index_data

def load_or_create_doc_index(client, docs):
    saved_items = {}

    # 기존 임베딩 불러오기
    if EMD_PATH.exists():
        index_data = load_saved_index()

        if (
            index_data.get("embedding_model") == EMBEDDING_MODEL_NAME
            and index_data.get("embedding_dimension") == EMBEDDING_DIMENSION
        ):
            for item in index_data["item"]:
                doc_id = item["document"]["id"]
                saved_items[doc_id] = item

    doc_index = []
    reused_count = 0
    created_count = 0

    print("\n=== 임베딩 데이터 확인 ===")

    for index, doc in enumerate(docs, start=1):
        doc_id = doc["id"]
        old_item = saved_items.get(doc_id)
        doc_text = prepare_document_for_embedding(doc)

        # 기존 임베딩 재사용
        if (
            old_item is not None
            and old_item.get("embedded_text") == doc_text
        ):
            doc_index.append({
                "document": doc,
                "embedding": old_item["embedding"],
                "embedded_text": doc_text
            })

            reused_count += 1

        # 신규 또는 수정된 문서만 임베딩 생성
        else:
            print(
                f"[{index}/{len(docs)}] "
                f"임베딩 생성: {doc['title']}"
            )

            embedding = create_embedding(client, doc_text)

            doc_index.append({
                "document": doc,
                "embedding": embedding,
                "embedded_text": doc_text
            })

            created_count += 1

    save_document_index(doc_index)

    print("\n=== 임베딩 처리 완료 ===")
    print("전체 문서:", len(doc_index))
    print("기존 임베딩 재사용:", reused_count)
    print("신규 임베딩 생성:", created_count)

    return doc_index