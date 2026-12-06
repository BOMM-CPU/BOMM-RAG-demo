import os
import chromadb
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

try:
    os.environ["ZHIPU_API_KEY"] = st.secrets["ZHIPU_API_KEY"]
except Exception:
    pass

emb = OpenAIEmbeddings(
    model="embedding-3",
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4",
    check_embedding_ctx_length=False,
)

llm = ChatOpenAI(
    model="glm-4-flash",
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4",
    temperature=0,
)

judge_prompt = ChatPromptTemplate.from_template(
    "下面是一段资料和一个问题。请判断这段资料对回答问题有多大帮助，"
    "只输出一个0到10的数字，不要解释。\n\n资料：{doc}\n\n问题：{question}"
)
judge_chain = judge_prompt | llm

answer_prompt = ChatPromptTemplate.from_template(
    "只根据下面的资料回答问题。资料里没有的内容不要编，不知道就说不知道。\n\n"
    "资料：{context}\n\n问题：{question}"
)
answer_chain = answer_prompt | llm

rewrite_prompt = ChatPromptTemplate.from_template(
    "你是检索助手。把下面这个问题改写成 3 种不同的问法。\n"
    "要求：\n"
    "1. 每种问法都要尽量使用正式术语\n"
    "2. 不要回答问题，只输出 3 行问句\n"
    "3. 每行一句，不要编号，不要解释\n\n"
    "问题：{question}"
)
rewrite_chain = rewrite_prompt | llm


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

st.title("我的知识库问答")
question = st.text_input("请输入你的问题：")

if st.button("提问"):
    if question == "":
        st.write("请先输入问题")
    else:
        with st.spinner("正在检索并思考…"):
            rw_out = rewrite_chain.invoke({"question": question})
            rewrites = [l.strip() for l in rw_out.content.split("\n") if l.strip()]

            docs = []
            vec = emb.embed_query(question)
            result = col.query(query_embeddings=[vec], n_results=8)
            for d in result["documents"][0]:
                docs.append(d)

            for rw in rewrites:
                vec = emb.embed_query(rw)
                result = col.query(query_embeddings=[vec], n_results=3)
                for d in result["documents"][0]:
                    if d not in docs:
                        docs.append(d)

            scored = []
            for doc in docs:
                r = judge_chain.invoke({"question": question, "doc": doc})
                scored.append((int(r.content.strip()), doc))

            with st.expander("检索与打分过程"):
                st.write("改写：", rewrites)
                for s, doc in scored:
                    st.write(f"得分 {s}：{doc[:20]}")

                good = []
                for s, doc in scored:
                    if s >= 5:
                        good.append((s, doc))

                good.sort(reverse=True)
                good = good[:3]

                context = ""
                for s, doc in good:
                    context += doc + "\n\n"

                if context == "":
                    st.write("知识库里没有找到相关资料，这个问题我答不了。")
                else:
                    answer = answer_chain.invoke({"context": context, "question": question})
                    st.write(answer.content)

                    st.write("依据的材料：")
                    for s, doc in good:
                        st.write(f"[{s} 分] {doc}")