import streamlit as st
from pages._ui import render_section_title

def render(state: dict) -> None:
    render_section_title("⚙️ NLP Preprocessing Pipeline", "Các bước làm sạch và chuẩn hóa văn bản trước khi huấn luyện.")

    st.markdown("""
    ### 1. Text Cleaning Steps (Các bước làm sạch)
    Để đảm bảo mô hình Machine Learning học được các đặc trưng quan trọng thay vì nhiễu, chúng tôi áp dụng một Pipeline NLP tiêu chuẩn:
    
    * **Lowercase**: Chuyển toàn bộ văn bản về chữ thường.
    * **Remove URLs**: Loại bỏ các đường link `http://...`
    * **Remove Punctuation**: Xóa các dấu câu dư thừa (`! ? , .`).
    * **Remove Numbers**: Loại bỏ các con số do chúng ít mang ý nghĩa ngữ nghĩa trong nhận diện tin giả.
    * **Remove Special Characters**: Loại bỏ các ký tự đặc biệt (`@, #, $...`).
    * **Stopwords Removal**: Sử dụng thư viện `NLTK` để loại bỏ các từ dừng tiếng Anh (VD: *the, is, in, at...*).
    * **Tokenization**: Tách câu thành các từ đơn lẻ.
    """)

    st.markdown("---")
    st.markdown("### 2. Feature Extraction: TF-IDF Vectorizer")
    
    st.info("**TF-IDF** (Term Frequency - Inverse Document Frequency) là phương pháp thống kê nhằm đánh giá mức độ quan trọng của một từ trong một tài liệu thuộc một tập hợp tài liệu.")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Cấu hình sử dụng:**
        * `max_features = 5000`: Giới hạn số lượng từ vựng véc-tơ để tối ưu hóa bộ nhớ.
        * `ngram_range = (1,2)`: Cân nhắc cả từ đơn lẻ (Unigram) và cụm 2 từ (Bigram).
        * `stop_words = 'english'`: Tích hợp loại bỏ stop words.
        """)
    with col2:
        st.code("""
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)
X_vectorized = vectorizer.fit_transform(X_text)
        """, language="python")

    st.success("✅ Phương pháp này giúp hệ thống học máy truyền thống (Logistic Regression, Naive Bayes...) hoạt động rất hiệu quả và tốc độ cao.")