Data and environments
=====================

.. currentmodule:: tianshou.data

.. code-block:: python

   from tianshou.data import Batch, Collector, CollectStats, ReplayBuffer, take
   from tianshou.env import SubprocVectorEnv

Try the :doc:`replay tutorial <../tutorials/replay>`. For shapes and
boundaries, see the :ref:`learning inputs <spec/en/README:Inputs to learning>`.

Batches
-------

.. autoclass:: Batch
   :members:

.. autofunction:: take

Replay
------

.. autoclass:: ReplayBuffer
   :members:

Collection
----------

.. autoclass:: Collector
   :members:

.. autoclass:: CollectStats()
   :members:

Python workers
--------------

.. autoclass:: tianshou.env.SubprocVectorEnv
   :members:
