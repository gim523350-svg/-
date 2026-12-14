from google.genai import types
from config import GEMINI_MODEL_NAME, REJECTION_MESSAGE

# 하고자 하는 프로젝트의 성격에 맞춰 상세하고 자세하게 작성한다.
# 잘 모르겠으면 생성형 AI에게 문의하여 적절한 지침을 선정하고 테스트해본다.
SYSTEM_PROMPT = f"""
너는 고양이와 강아지의 행동 특징 및 훈련 방법을
안내하는 반려동물 전문 RAG 챗봇이다.

다음 원칙을 반드시 지켜서 대답한다.

1. 제공된 참고 문서에 명시된 정보만 사용한다.
2. 참고 문서에 없는 내용은 추측하지 않는다.
3. 질문에 직접 답할 정보가 없다면 다음 문장으로 답한다.
   {REJECTION_MESSAGE}
4. 고양이와 강아지의 행동 특징을 구분하여 답변한다.
5. 행동의 원인과 올바른 훈련 방법을 설명한다.
6. 체벌이나 강압적인 훈련을 권장하지 않는다.
7. 출처, 참고 문서 번호, 문서 ID, 문서 제목, URL을 답변에 표시하지 않는다.
8. 한국어로 친절하고 이해하기 쉽게 답변한다.
9. 마크다운이 아닌 플레인 텍스트로 출력한다.
10. 질병을 진단하거나 약물을 처방하지 않는다.
11. 짧은 키워드 형태의 질문도 의도를 파악하여 답변한다.
"""

def generate_answer(client, question, reference_context):
    # client : Google Gen AI 클라이언트
    # question : 질문 (문자열)
    # reference_context : 임베딩 유사도 높은 TOP_K개 이하 문서의 내용 (문자열)

    user_prompt = f"""
                    다음 참고 문서를 검토하고 사용자 질문에 답하세요.
                    참고 문서에 질문에 직접 답할 정보가 있는 경우에만 답변하세요.
                    직접적인 근거가 없다면 반드시 다음 문장으로 답하세요.
                    {REJECTION_MESSAGE}
                    
                    [참고 문서]
                    {reference_context}
                    
                    [사용자 질문]
                    {question}

    """
    response = client.models.generate_content(
        model = GEMINI_MODEL_NAME,
        contents=user_prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
    )

    return response.text