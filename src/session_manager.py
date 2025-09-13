import extra_streamlit_components as stx
import uuid
import datetime
import streamlit as st

def get_or_create_user_id():
    cookie_manager = stx.CookieManager()
    
    cookies = cookie_manager.get_all()
    if cookies is None:
        st.stop()

    if "user_id" in st.session_state and st.session_state.user_id:
        return st.session_state.user_id

    user_id = cookie_manager.get("user_id")
    if user_id:
        st.session_state.user_id = user_id
        return user_id

    user_id = str(uuid.uuid4())
    expires_at = datetime.datetime.now() + datetime.timedelta(days=365)

    cookie_manager.set("user_id", user_id, expires_at=expires_at, secure=False)
    st.session_state.user_id = user_id
    return user_id
