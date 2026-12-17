"""Deliberate fail-closed integration boundary. Codex Round8 must replace
this hold implementation with exact reviewed native-compatible adapter.
Never claim a stub is an engine or enable it using an owner flag alone."""
def verify_adapter(grant,root):
    return False
def exact_session(model,grant,root):
    raise PermissionError("Round8 native DurableJournal compatibility not reviewed")
