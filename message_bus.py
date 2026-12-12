"""Bus de messages asynchrone : une boîte aux lettres par agent."""

MAX_PAR_BOITE = 500   # garde-fou : au-delà, on jette les plus anciens


class MessageBus:
    def __init__(self):
        self.boites = {}   # id_agent -> liste de messages en attente

    # ------------------------------------------------------------
    #  Gestion des agents
    # ------------------------------------------------------------
    def enregistrer_agent(self, agent_id):
        """Crée une boîte vide (sans effet si elle existe déjà)."""
        self.boites.setdefault(agent_id, [])

    def desenregistrer_agent(self, agent_id):
        """Supprime la boîte d'un agent retiré ou crashé."""
        self.boites.pop(agent_id, None)

    # ------------------------------------------------------------
    #  Envoi
    # ------------------------------------------------------------
    def _deposer(self, agent_id, message):
        boite = self.boites.get(agent_id)
        if boite is None:
            return                      # destinataire inconnu : message perdu
        boite.append(message)
        if len(boite) > MAX_PAR_BOITE:
            del boite[:len(boite) - MAX_PAR_BOITE]

    def envoyer(self, message):
        """Distribue un message. receiver == "broadcast" : tous sauf l'émetteur."""
        destinataire = message.get("receiver", "broadcast")
        emetteur = message.get("sender")
        if destinataire == "broadcast":
            for agent_id in self.boites:
                if agent_id != emetteur:
                    self._deposer(agent_id, message)
        else:
            self._deposer(destinataire, message)

    def distribuer_messages(self, messages_sortants):
        """Injecte la liste retournée par Drone.etape() dans les bonnes boîtes."""
        for msg in messages_sortants:
            self.envoyer(msg)

    # ------------------------------------------------------------
    #  Réception
    # ------------------------------------------------------------
    def recevoir(self, agent_id):
        """Vide et retourne la boîte d'un agent (liste vide si inconnu)."""
        boite = self.boites.get(agent_id)
        if not boite:
            return []
        self.boites[agent_id] = []
        return boite
