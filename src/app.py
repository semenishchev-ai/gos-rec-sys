import streamlit as st
import pandas as pd
from search import BookSearcher

st.set_page_config(
    page_title="Рекомендательная система для поиска книг",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stTextInput > div > div > input {
        background-color: #ffffff;
        color: black;
        border-radius: 10px;
        padding: 10px;
    }
    .stTextInput > div > div > input::placeholder {
        color: black;
    }
    .book-card {
        padding: 1rem;
        border-radius: 10px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_searcher():
    return BookSearcher()

def main():
    st.title("Рекомендательная система для поиска книг")
    st.markdown("""
    Введите описание книги, которую вы хотите найти.
    """)
    
    with st.spinner("Загрузка модели..."):
        try:
            searcher = get_searcher()
        except Exception as e:
            st.error(f"Ошибка загрузки модели: {e}")
            st.info("Запустите сначала скрипт: `sh src/run_pipeline.sh`")
            return

    query = st.text_input("Введите описание книги", placeholder="Введите описание книги", label_visibility="collapsed")
    
    if query:
        with st.spinner(f"Поиск книг по описанию '{query}'..."):
            results = searcher.search(query, k=10)
        
        st.markdown(f"### Найдено {len(results)} книг")
        
        for res in results:
            with st.container():
                col1, col2 = st.columns([1, 5])
                
                with col1:
                    if res['image']:
                        st.image(res['image'], width=120)
                    else:
                        st.markdown("*Нет обложки*")
                
                with col2:
                    st.subheader(f"{res['rank']}. {res['title']}")
                    st.caption(f"Found via: {res.get('source', 'Unknown')}")
                    st.markdown(f"**Автор:** {res['authors']}  &nbsp; | &nbsp; **Рейтинг:** ⭐ {res['rating']}")
                    
                    desc = res['description']
                    if len(desc) > 300:
                         st.write(desc[:300] + "...")
                         with st.expander("Полное описание"):
                             st.write(desc)
                    else:
                        st.write(desc)
                st.markdown("---")

if __name__ == "__main__":
    main()
