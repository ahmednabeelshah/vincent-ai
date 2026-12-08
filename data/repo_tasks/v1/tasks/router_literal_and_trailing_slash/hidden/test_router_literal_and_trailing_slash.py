from router import NotFound, Router


def outcome(router, method, path):
    try:
        return router.dispatch(method, path)
    except NotFound as error:
        return "404:" + error.path


def build():
    router = Router()
    router.add("GET", "/v1.0/items", lambda: "items")
    router.add("GET", "/v1.0/items/<int:item_id>", lambda item_id: "item-%d" % item_id)
    router.add("GET", "/", lambda: "root")
    router.add("GET", "/files/<path:name>", lambda name: "file:" + name)
    router.add("GET", "/a+b", lambda: "plus")
    return router


def test_literal_dots():
    r = build()
    return [outcome(r, "GET", "/v1.0/items"), outcome(r, "GET", "/v1x0/items"), outcome(r, "GET", "/v1.0/items/7")]


def test_trailing_slash():
    r = build()
    return [outcome(r, "GET", "/v1.0/items/"), outcome(r, "GET", "/v1.0/items/7/"), outcome(r, "GET", "/"),
            outcome(r, "get", "v1.0/items")]


def test_special_literals():
    r = build()
    return [outcome(r, "GET", "/a+b"), outcome(r, "GET", "/aab"), outcome(r, "GET", "/files/x/y.txt")]
