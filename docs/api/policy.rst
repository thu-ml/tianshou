Policy interface
================

.. currentmodule:: tianshou.policy

Import the policies from ``tianshou.policy``. They are PyTorch modules.
Use :meth:`BasePolicy.update` to draw a fresh batch or
:meth:`BasePolicy.learn` to use rows you have already selected.

In the type annotations, ``Array`` is a NumPy array and ``Columns``
is a dictionary keyed by field name. ``Obs`` and ``State`` can be
nested dictionaries or tuples of tensors. ``Input`` can also carry
replay history that the policy unrolls for the model. ``Metrics``
maps names to numbers or nested metrics. An ``OptimizerFactory``
builds an optimizer from the supplied model parameters.

Acting and learning
-------------------

.. autoclass:: BasePolicy()
   :members: forward, update, learn, act, device

Temporal-difference targets
---------------------------

See the :ref:`return, relabeling and priority calculations <spec/references:Replay>`
and the :ref:`additional terms for soft returns <spec/references:Soft returns>`.

.. autoclass:: tianshou.policy.returns.NStepPolicy
   :members: compute_nstep_return, optimize_batch, learn

.. autoclass:: tianshou.policy.returns.NStepReturn

Multiple players
----------------

.. autoclass:: MultiAgentPolicyManager
   :members: forward, learn, train
