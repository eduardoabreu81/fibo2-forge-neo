# FIBO 2 support for Forge Neo
# The fibo2 UI preset in both preset systems of Forge Neo: the registry (register_arch, from on_ui_settings) and the
# older per-architecture tables (PresetArch member + presets.register).

import enum
import importlib
import types
import unittest

from tests.forge_stubs import installed, module

SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def registry(builtin=("sd", "krea2")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


class TestRegistry(unittest.TestCase):
    def stubs(self, presets_module):
        script_callbacks, added = callbacks()
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module, "modules.script_callbacks": script_callbacks}
        return stubs, added

    def test_registers_at_ui_settings(self):
        presets_module, registered = registry()
        stubs, added = self.stubs(presets_module)
        with installed(stubs):
            presets = importlib.import_module("forge_fibo2.native.presets")
            self.assertTrue(presets.uses_registry())
            presets.register()  # the tables' path does nothing here
            self.assertEqual(registered, {})
            presets.hook()
            self.assertEqual(len(added), 1)
            added[0]()
            added[0]()  # a second UI build in the same run: already there, no error
        preset = registered["fibo2"]
        self.assertEqual((preset["name"], preset["arch"]), ("FIBO 2.0", "fibo2"))
        self.assertEqual((preset["t2i"]["sampler"], preset["t2i"]["scheduler"], preset["t2i"]["step"],
                          preset["t2i"]["cfg"]), ("Euler", "Simple", 50, 5.0))
        self.assertEqual(preset["hr"]["sampler"], "Use same sampler")
        # no Shift slider and no shift value: the engine sets it from the size
        self.assertNotIn("shift", preset)
        for part in ("t2i", "hr", "i2i"):
            self.assertLessEqual(set(preset[part]), SAMPLING - {"shift"})
            self.assertEqual((preset[part]["width"], preset[part]["height"]), (0, 0))

    def test_leaves_a_built_in_fibo2_alone(self):
        presets_module, registered = registry(builtin=("sd", "fibo2"))
        stubs, added = self.stubs(presets_module)
        with installed(stubs):
            presets = importlib.import_module("forge_fibo2.native.presets")
            presets.hook()
            added[0]()
        self.assertEqual(registered, {})


class TestTables(unittest.TestCase):
    def test_adds_member_and_options(self):
        PresetArch = enum.Enum("PresetArch", {"sd": 1, "krea2": 2})
        tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG")}

        def register(templates):
            for arch in PresetArch:
                templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
                templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

        added = {}
        opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": module("modules_forge.presets", PresetArch=PresetArch, register=register,
                                                 **tables),
                 "modules.shared": module("modules.shared", opts=opts)}
        with installed(stubs):
            presets = importlib.import_module("forge_fibo2.native.presets")
            self.assertFalse(presets.uses_registry())
            presets.hook()  # nothing to hook without the registry
            presets.register()
        self.assertIn("fibo2", PresetArch.__members__)
        self.assertEqual(tables["SCHEDULERS"][PresetArch["fibo2"]], "Simple")
        self.assertEqual(sorted(added), ["fibo2_t2i_step", "forge_checkpoint_fibo2"])
        self.assertEqual(added["fibo2_t2i_step"].default, 50)


if __name__ == "__main__":
    unittest.main()
