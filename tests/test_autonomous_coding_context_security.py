from vincent.autonomous_coding.context import retrieve_context

def test_context_never_reads_secret_named_files(tmp_path):
    (tmp_path/"src").mkdir()
    (tmp_path/"src"/"safe.py").write_text("def safe_function(): return True\n")
    (tmp_path/"src"/"api_key_secret.py").write_text("TOKEN = 'do-not-read'\n")
    result=retrieve_context(tmp_path,"safe function")
    assert all("api_key_secret.py" not in path for path,_ in result)
    assert all("do-not-read" not in body for _,body in result)
