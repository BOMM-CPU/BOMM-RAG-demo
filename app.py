import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

import os
import chromadb
from dotenv import load_dotenv


load_dotenv()
try:
    os.environ["ZHIPU_API_KEY"] = st.secrets["ZHIPU_API_KEY"]
except Exception:
    pass

emb = OpenAIEmbeddings(
    model="embedding-3",
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    check_embedding_ctx_length=False,
)
llm = ChatOpenAI(
    model="glm-4-flash",
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    temperature=0,
)
judge = ChatPromptTemplate.from_template(
    "判断下面的资料能否回答这个问题。只输出一个0到10的数字，不要解释。\n\n"
    "问题：{question}\n资料：{doc}")\


judge_chain = judge|llm

answer_prompt = ChatPromptTemplate.from_template(
    "只根据下面的资料回答问题。如果资料里没有答案，就说“资料里没有提到”。\n\n"
    "资料：{context}\n问题：{question}"
)

answer_chain = answer_prompt | llm
@st.cache_resource
def load_col():
    with open("db.txt", encoding="utf-8") as f:
        content = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=15,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks2 = splitter.split_text(content)
    chunks2 = [c for c in chunks2 if len(c.strip()) >= 10]

    client = chromadb.PersistentClient(path="./chroma_db")
    col = client.get_or_create_collection("db_v1")

    if col.count() == 0:
        vecs = emb.embed_documents(chunks2)
        col.add(
            ids=[str(i) for i in range(len(chunks2))],
            documents=chunks2,
            embeddings=vecs,
        )

    return col


col = load_col()
print("库里现在有", col.count(), "段")

st.title("我的知识库问答")

question = st.text_input("请输入你的问题：")

if st.button("提问"):
    if question == "":
        st.write("请先输入问题")
    else:
        with st.spinner("正在检索并思考..."):
            vec = emb.embed_query(question)
            result = col.query(query_embeddings=[vec], n_results=12)
            docs = result["documents"][0]

        scored = []
        for doc in docs:

            r = judge_chain.invoke({"question": question, "doc": doc})
            scored.append((int(r.content.strip()), doc))

        with st.expander("检索与打分过程"):
            for s, doc in scored:
                st.write(f"得分 {s}：{doc[:20]}")
        context = ""
        for s, doc in scored:
            if s >= 5:
                context += doc + "\n\n"
        if context == "":
            st.write("知识库里没有找到相关资料，这个问题我答不了。")
        else:
            answer = answer_chain.invoke({"context": context, "question": question})
            st.write(answer.content)

            st.write("依据的材料：")
            for s, doc in scored:
                if s >= 5:
                    st.write(f"[{s} 分] {doc}")