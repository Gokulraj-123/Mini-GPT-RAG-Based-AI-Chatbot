import re
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def clean_section(text):
    cleaned = re.sub(r'[_•●]+', ' ', text)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def clean_section(text):
    cleaned = re.sub(r'[_•●]+', ' ', text)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def clean_text(text):
    cleaned = re.sub(r'[_•●]+', ' ', text)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    cleaned = cleaned.strip()
    return cleaned


def extract_sections(text):
    pattern = r'(SUMMARY\s+__+|SKILLS\s+__+|CERTIFICATIONS\s+__+|EDUCATION\s+__+|PROJECTS\s+WORKS\s+|PROJECTS\s+__+)'
    parts = re.split(pattern, text)

    sections = {}
    name_block = parts[0].strip()
    if name_block:
        name_match = re.match(r'^([A-Z ]+?)\s{2,}Chennai', name_block)
        if name_match:
            sections['NAME'] = clean_section(name_match.group(1))
        else:
            sections['NAME'] = clean_section(name_block.split('Chennai')[0])
        sections['CONTACT'] = clean_section(name_block)

    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        content = parts[i + 1] if i + 1 < len(parts) else ''
        normalized = heading.split()[0]
        if heading.startswith('PROJECTS'):
            normalized = 'PROJECTS'
        sections[normalized] = clean_section(content)

    return sections


# Load and process PDF
loader = PyPDFLoader('data.pdf')
docs = loader.load()
full_text = ' '.join([doc.page_content for doc in docs])
sections = extract_sections(full_text)

# Build a FAISS retriever for fallback queries
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100,
    separators=['\n\n', '\n', '●', '.', ' ']
)
chunk_docs = splitter.split_documents(docs)
embeddings = HuggingFaceEmbeddings(model_name='all-mpnet-base-v2')
db = FAISS.from_documents(chunk_docs, embeddings)
retriever = db.as_retriever(search_kwargs={'k': 5, 'fetch_k': 10})


def get_section_answer(query):
    q = query.lower()
    if 'name' in q:
        return sections.get('NAME', sections.get('CONTACT', ''))
    if any(k in q for k in ['qualification', 'education', 'degree', 'college', 'university', 'course', 'b.tech', 'cgpa']):
        return sections.get('EDUCATION', sections.get('SUMMARY', ''))
    if any(k in q for k in ['project', 'product', 'work', 'experience', 'designed', 'developed', 'works', 'smart hydration', 'dashboard', 'home control']):
        return sections.get('PROJECTS', '')
    if any(k in q for k in ['ai', 'artificial intelligence', 'nlp', 'machine learning', 'data science']):
        return sections.get('SUMMARY', sections.get('PROJECTS', ''))
    if any(k in q for k in ['skill', 'expertise', 'proficiency', 'power bi', 'python', 'sql', 'excel', 'data analysis', 'technology', 'technologies', 'tools']):
        return sections.get('SKILLS', sections.get('SUMMARY', ''))
    if any(k in q for k in ['certification', 'certified', 'coursera', 'aws', 'oracle', 'nptel', 'tata', 'course']):
        return sections.get('CERTIFICATIONS', '')
    if any(k in q for k in ['summary', 'aspiring', 'data analyst', 'data science', 'seeking']):
        return sections.get('SUMMARY', '')
    if any(k in q for k in ['where', 'from', 'location', 'city', 'chennai']):
        return sections.get('CONTACT', sections.get('NAME', ''))
    if any(k in q for k in ['language', 'languages', 'english', 'tamil']):
        return sections.get('SKILLS', '')
    return ''


def get_answer(query):
    try:
        section_answer = get_section_answer(query)
        if section_answer:
            return section_answer

        docs = retriever.invoke(query)
        context_parts = [clean_text(doc.page_content) for doc in docs if doc.page_content.strip()]
        if not context_parts:
            return 'I don\'t know. No relevant information found in the document.'

        # Return only the top relevant chunk for general queries
        return context_parts[0]
    except Exception as e:
        return f'Error: {str(e)}'

