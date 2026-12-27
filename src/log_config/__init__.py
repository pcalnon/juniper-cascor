#!/usr/bin/env python
"""
Project:       Juniper
Prototype:     Cascade Correlation Neural Network
File Name:     __init__.py
Author:        Paul Calnon

Date Created:  2026-01-15
Last Modified: 2026-01-15

License:       MIT License
Copyright:     Copyright (c) 2024-2026 Paul Calnon

Description:
    Package initialization for log_config module.
"""

import logging

# LR-85 (juniper-ml logging plan PR 3.5, carried by PR 2.1): a library configures no handler of its own; its top-level
# logger gets a NullHandler, so a host that configures nothing sees no "No handlers could be found" output and a host
# that does configure logging decides where the records go. cascor's own YAML replaces this logger's handlers.
logging.getLogger("juniper").addHandler(logging.NullHandler())
