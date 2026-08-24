import json
import logging
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import RedisChatMessageHistory
import config
from doc_ingestion import get_vectorstore

logger = logging.getLogger("RAGBackend")

class RAGBackend:
    def __init__(self):
        # General LLM instance for standard generation
        self.llm = ChatGroq(
            model_name=config.DEFAULT_MODEL,
            groq_api_key=config.GROQ_API_KEY
        )
        # Dedicated lightweight LLM instance strictly for JSON intent parsing
        self.json_llm = ChatGroq(
            model_name=config.DEFAULT_MODEL,  # Ultra-fast, highly reliable for intent classification
            groq_api_key=config.GROQ_API_KEY,
            model_kwargs={"response_format": {"type": "json_object"}}  # Force standard JSON mode
        )

    def get_history(self, user_id: str):
        return RedisChatMessageHistory(session_id=user_id, url=config.REDIS_URL)

    def analyze_query(self, user_query: str, history_messages: list) -> dict:
        """Analyzes query history to rephrase intent (GREETING, GENERAL, PDF_QUERY)."""
        analysis_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "You are an AI assistant. Analyze the user query and chat history.\n"
             "1. Rephrase the query to be a standalone query if dependent on previous context.\n"
             "2. Identify intent strictly as one of: ['GREETING', 'PDF_QUERY'].\n\n"
             "Respond strictly with a JSON object containing keys 'rephrased_query' and 'intent'."
            ),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])

        formatted_prompt = analysis_prompt.invoke({
            "history": history_messages,
            "input": user_query
        })
        
        try:
            # Use json_llm which forces raw JSON mode without invoking function tools
            response = self.json_llm.invoke(formatted_prompt)
            content = response.content.strip()
            
            # Clean Markdown formatting if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
                
            return json.loads(content)
        except Exception as e:
            logger.warning(f"Intent parsing fallback triggered due to: {e}")
            return {"rephrased_query": user_query, "intent": "PDF_QUERY"}

    def run_rag_pipeline(self, user_id: str, user_query: str) -> dict:
        history_obj = self.get_history(user_id)
        chat_history = history_obj.messages

        analysis = self.analyze_query(user_query, chat_history)
        intent = analysis.get("intent", "PDF_QUERY")
        rephrased_query = analysis.get("rephrased_query", user_query)

        logger.info(f"User: {user_id} | Intent: {intent} | Rephrased: {rephrased_query}")

        if intent == "GREETING":
            response_text = "Hello! I am your PDF Assistant. How can I help you with your loaded documents?"

        else:  # PDF_QUERY
            vectorstore = get_vectorstore()
            if not vectorstore:
                response_text = "No PDF vector index found. Please run document ingestion first."
            else:
                retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
                docs = retriever.invoke(rephrased_query)
                context = "\n\n".join([d.page_content for d in docs])
                rag_prompt = ChatPromptTemplate.from_messages([
                    ("system", """You are an expert AI documentation assistant.

                Core Directives:
                1. Answer the user question using ONLY the retrieved document context below.
                2. If the context does not contain enough information, respond: "The provided documents do not contain enough information to answer this question."
                3. Do NOT make up information or rely on external knowledge outside the provided context.
                4. Keep your answer clear, direct, and well-structured using Markdown headings or bullet points.

                Context:
                {context}"""),
                    MessagesPlaceholder(variable_name="history"),
                    ("human", "{input}")
                ])
                formatted = rag_prompt.invoke({
                    "context": context,
                    "history": chat_history,
                    "input": rephrased_query
                })
                response_text = self.llm.invoke(formatted).content

        # Record conversation step in Redis
        history_obj.add_user_message(user_query)
        history_obj.add_ai_message(response_text)

        return {
            "intent": intent,
            "rephrased_query": rephrased_query,
            "response": response_text
        }