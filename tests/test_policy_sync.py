from unittest.mock import Mock

import pytest

from feishu_rag.models import Chunk
from feishu_rag.store import IndexStore, PreparedDocument
from feishu_rag.sync import sync_wiki_space


def test_regulations_sync_tracks_changes_permissions_and_reviewed_scans(tmp_path):
    db = IndexStore(tmp_path / "policy.db")
    cli = Mock()
    folder = dict(node_token="root", obj_token="parent", obj_type="docx", title="制度", has_child=True)
    def file(token, title):
        return dict(node_token=token, obj_token=token, obj_type="file", title=title, has_child=False)
    children = [file("invoice", "通知.txt"), file("private", "受限.txt")]
    cli.list_wiki_nodes.side_effect = lambda space, **kw: {
        "data": {"items": children if kw["parent_node_token"] else [folder], "has_more": False}}
    allowed = {"invoice", "trip", "bad"}
    cli.tenant_readable.side_effect = lambda token, kind: token in allowed
    data = {"invoice": "无票支出须审批".encode(), "trip": b"verified", "bad": b"not a PDF"}
    cli.download_file.side_effect = data.__getitem__
    def sync():
        return sync_wiki_space("policy", cli, db, tenant_policies=True)
    try:
        assert sync().indexed == 1
        cli.download_file.assert_called_once_with("invoice")
        assert db.search("无票支出") and not db.search("受限")
        assert sync().indexed == 0
        import hashlib
        sid = "feishu:policy:trip"
        db.apply_document_snapshot([PreparedDocument(
            sid, "差旅.pdf", "wiki/policy/trip", hashlib.sha256(data["trip"]).hexdigest(),
            (Chunk("scan", sid, "差旅.pdf", "出差前提交申请", 3),), "policy",
            document_version="A0", parser_version="pdf-verified-v1", markdown="核对版")])
        children.extend([file("trip", "差旅.pdf"), file("bad", "损坏.pdf")])
        data["invoice"] = "新的审批要求".encode()
        assert sync().indexed == 1
        assert db.fulltext_candidates("差旅.pdf", None, exact_only=True)[0]["markdown"] == "核对版"
        assert db.search("新的审批要求") and not db.search("无票支出")
        allowed.remove("trip")
        assert sync().deleted == 1
        assert not db.part_catalog("", "差旅", None)
        children.clear()
        assert sync().deleted == 1
    finally:
        db.close()


@pytest.mark.parametrize("value,expected", [
    ("tenant_readable", True), ("tenant_editable", True), ("closed", False), ("unknown", False),
])
def test_policy_public_permission(value, expected):
    from feishu_rag.feishu_client import FeishuClient
    c = FeishuClient("app", "dummy")
    c.tenant_access_token = Mock(return_value="token")
    c._raw_request = Mock(return_value={"data": {"permission_public": {"link_share_entity": value}}})
    assert c.tenant_readable("example", "file") is expected
    assert c._raw_request.call_args.kwargs["query"] == {"type": "file"}


def test_policy_start_date_filters_old_files_but_walks_old_folders(tmp_path):
    db = IndexStore(tmp_path / "policies.db")
    cli = Mock()
    nodes = [dict(node_token=k, obj_token=k, obj_type="file", title=k+".txt",
                  node_create_time=str(n), has_child=False) for k,n in [("old",9),("first",10),("new",11)]]
    parent = dict(node_token="folder", obj_token="folder", obj_type="docx", title="制度",
                  node_create_time="1", has_child=True)
    cli.list_wiki_nodes.side_effect = lambda space, **kw: {
        "data": {"items": nodes if kw["parent_node_token"] else [parent], "has_more": False}}
    cli.tenant_readable.return_value = True
    cli.download_file.return_value = "审批制度".encode()
    try:
        def run():
            return sync_wiki_space("policy", cli, db, tenant_policies=True, policy_since=10)
        assert run().indexed == 2
        assert db.part_catalog("", "", None) == ["first.txt", "new.txt"]
        assert [call.args[0] for call in cli.download_file.call_args_list] == ["first", "new"]
        nodes.append(dict(nodes[-1], node_token="upload", obj_token="upload", title="upload.txt",
                          node_create_time="12"))
        assert run().indexed == 1 and run().indexed == 0
        assert db.count_chunks() == 3
    finally:
        db.close()
