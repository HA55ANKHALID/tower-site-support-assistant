import os
import streamlit as st
from tower_agent import TowerAssistant, TowerData
from retrieval import configure_key
st.set_page_config(page_title='Tower Site Support Assistant',page_icon='📡',layout='wide')
st.title('Tower Site Support Assistant')
st.caption('JazzWorld · Module 8 · Fictional training records only')
st.warning('Read-only training demo. Not an operational guide or a live monitoring service.')
try:
    for key in ('GOOGLE_API_KEY','GEMINI_MODEL','GEMINI_EMBED_MODEL'):
        if key in st.secrets and st.secrets[key]: os.environ[key]=str(st.secrets[key])
except Exception:
    pass
if not configure_key():
    st.error('Configure GOOGLE_API_KEY in Streamlit Secrets or your local .env file.'); st.stop()
@st.cache_resource
def get_assistant():
    return TowerAssistant()
data=TowerData()
with st.sidebar:
    st.header('Evidence selection')
    site=st.selectbox('Site', ['']+sorted(data.sites),format_func=lambda x:x or 'Not supplied')
    artifact=st.selectbox('Supplied panel', ['']+[a['artifact_id'] for a in data.artifacts.values() if a['category']=='field_panel'],format_func=lambda x:x or 'Not supplied')
    if artifact: st.image(str(data.path(artifact)),caption=artifact)
    st.caption('Only allow-listed starter-pack images can be retrieved.')
question=st.text_area('Field engineer question',value='The equipment panel shows warning A-17. What does it mean, what procedure should I follow, and has this happened here before?')
if st.button('Ask assistant',type='primary',disabled=not question.strip()):
    try:
        with st.spinner('Retrieving evidence and generating answer…'):
            st.session_state['result']=get_assistant().ask(question,site,artifact)
    except Exception as exc: st.error('Request failed: '+type(exc).__name__+'. Check credentials, model and quota.'); st.session_state.pop('result',None)
if 'result' in st.session_state:
    result=st.session_state['result']
    st.subheader('Answer'); st.write(result['answer'])
    if result['status']!='completed': st.error('Agent did not complete successfully.')
    for aid in result['images']:
        st.image(str(data.path(aid)),caption=f"{aid} · {data.artifacts[aid]['category']}",width=600)
    with st.expander('Evidence and tool trace'):
        st.write('Retrieved chunk IDs:',result['chunk_ids']); st.write('Citations in answer:',result['cited_evidence']); st.json(result['trace'])
