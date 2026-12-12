"""Bus de messages : une boîte par agent, abonnements par type (T4)."""
from collections import Counter

MAX_PAR_BOITE = 500


class MessageBus:
    def __init__(self):
        self.boites = {}
        self.abonnements = {}          # agent -> None (tout) | set de clés
        self.compteurs = Counter()     # performative -> nb envoyés
        self.nb_copies = 0             # copies réellement déposées

    def enregistrer_agent(self, agent_id, abonnements=None):
        self.boites.setdefault(agent_id, [])
        self.abonnements[agent_id] = None if abonnements is None else set(abonnements)

    def desenregistrer_agent(self, agent_id):
        self.boites.pop(agent_id, None)
        self.abonnements.pop(agent_id, None)

    def ajouter_abonnements(self, agent_id, cles):
        s = self.abonnements.get(agent_id)
        if s is not None:
            s.update(cles)

    def retirer_abonnements(self, agent_id, cles):
        s = self.abonnements.get(agent_id)
        if s is not None:
            s.difference_update(cles)

    @staticmethod
    def cle(message):
        t = (message.get("content") or {}).get("type")
        perf = message.get("performative", "?")
        return f"{perf}:{t}" if t else perf

    def _deposer(self, agent_id, message):
        boite = self.boites.get(agent_id)
        if boite is None:
            return
        boite.append(dict(message))
        self.nb_copies += 1
        if len(boite) > MAX_PAR_BOITE:
            del boite[:len(boite) - MAX_PAR_BOITE]

    def envoyer(self, message):
        self.compteurs[message.get("performative", "?")] += 1
        dest = message.get("receiver", "broadcast")
        emetteur = message.get("sender")
        if dest == "broadcast":
            cle = self.cle(message)
            for agent_id, abo in self.abonnements.items():
                if agent_id != emetteur and (abo is None or cle in abo):
                    self._deposer(agent_id, message)
        else:
            self._deposer(dest, message)

    def distribuer_messages(self, messages_sortants):
        for msg in messages_sortants:
            self.envoyer(msg)

    def recevoir(self, agent_id):
        boite = self.boites.get(agent_id)
        if not boite:
            return []
        self.boites[agent_id] = []
        return boite

    def total_messages(self):
        return sum(self.compteurs.values())