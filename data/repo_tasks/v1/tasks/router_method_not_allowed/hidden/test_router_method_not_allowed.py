import router
from router import NotFound, Router


def outcome(r, method, path):
    try:
        return r.dispatch(method, path)
    except router.MethodNotAllowed as error:
        return ["405", error.path, error.allowed]
    except NotFound as error:
        return ["404", error.path]


def build():
    r = Router()
    r.add("POST", "/users", lambda: "create")
    r.add("GET", "/users", lambda: "list")
    r.add("GET", "/users/<int:uid>", lambda uid: "get-%d" % uid)
    r.add("DELETE", "/users/<int:uid>", lambda uid: "del-%d" % uid)
    r.add("GET", "/ping", lambda: "get-ping")
    r.add("HEAD", "/ping", lambda: "head-ping")
    return r


def test_method_not_allowed():
    r = build()
    return [outcome(r, "PUT", "/users"), outcome(r, "patch", "/users/3")]


def test_head_fallback():
    r = build()
    return [outcome(r, "HEAD", "/users"), outcome(r, "HEAD", "/users/9"), outcome(r, "HEAD", "/ping")]


def test_not_found_unchanged():
    r = build()
    return [outcome(r, "GET", "/nope"), outcome(r, "POST", "/users"), outcome(r, "GET", "/users/x")]


def test_hierarchy():
    names = [cls.__name__ for cls in router.MethodNotAllowed.__mro__[:3]]
    return names + ["same" if router.errors.MethodNotAllowed is router.MethodNotAllowed else "different"]
