class MessageBus:
    """Bus de messages asynchrones : boîtes aux lettres par agent."""

    def __init__(self):
        self.boites = {}  # agent_id -> list[message]

    def envoyer(self, message):
        dest = message.get("receiver")
        if dest is None:
            return
        if dest == "broadcast":
            for aid in list(self.boites.keys()):
                if aid != message.get("sender"):
                    self.boites[aid].append(message.copy())
        elif isinstance(dest, (list, tuple, set)):
            for d in dest:
                if d != message.get("sender"):
                    self.boites.setdefault(d, []).append(message.copy())
        else:
            self.boites.setdefault(dest, []).append(message.copy())

    def recevoir(self, agent_id):
        msgs = self.boites.get(agent_id, [])
        self.boites[agent_id] = []
        return [m for m in msgs if m.get("sender") != agent_id]