Off-policy actor-critic
=======================

.. currentmodule:: tianshou.policy

Import these classes from ``tianshou.policy``. Supply a sequence of
distinct critics, even for one critic. For a continuous action of width
``A``, each critic takes ``action=`` and returns a scalar per action.
:class:`~tianshou.utils.net.common.MLP` supports this with ``cond=A``.
See the :ref:`objectives and update order <spec/references:Actor-critic>`
and the :download:`Pendulum script <../../examples/pendulum.py>`.

.. _actor-critic-options:

Shared actor-critic options
---------------------------

The common defaults come from the shared constructor.
:class:`DiscreteCRRPolicy` overrides ``tau``.

.. literalinclude:: ../../tianshou/policy/actor_critic.py
   :pyobject: _ActorCritic.__init__
   :start-at: tau:
   :end-before: **opts:
   :dedent: 8

``tau`` is the fraction of online parameters copied at each target
update. ``gamma`` discounts rewards per step. Pass a callable such as
``functools.partial(torch.optim.Adam, lr=3e-4)`` for ``optim``.
Set ``actor_optim`` or ``critic_optim`` to override it for one side.
All critics share one optimizer.

Deterministic actors
--------------------

.. autoclass:: DDPGPolicy

.. autoclass:: TD3Policy

Entropy-regularized actors
--------------------------

.. autoclass:: SACPolicy
   :members: alpha, actor_loss, update_actor

.. autoclass:: DiscreteSACPolicy

.. autoclass:: REDQPolicy
