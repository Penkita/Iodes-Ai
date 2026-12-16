"""Pruebas de IODES AI. Ejecutar:  python -m unittest -v

Usan modelos diminutos y archivos temporales: no tocan tus datos ni tus pesos.
"""
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config as C
import iodes
import motor as M

VOCAB = M.construir_vocab("hola adios")


def modelo_pequeno(semilla=0, d_model=8, block_size=24):
    random.seed(semilla)
    return M.MiniTransformer(VOCAB, d_model, block_size)


class TestAutograd(unittest.TestCase):
    def test_operaciones_basicas(self):
        a, b = M.Valor(2.0), M.Valor(-3.0)
        c = (a * b + a ** 2 - b / a).relu() + (1 - a).exp() + (1 / a).log()
        c.backward()
        eps = 1e-6

        def f(x, y):
            return (max(0.0, x * y + x ** 2 - y / x) + math.exp(1 - x) + math.log(1 / x))

        self.assertAlmostEqual(a.grad, (f(2 + eps, -3) - f(2 - eps, -3)) / (2 * eps), places=4)
        self.assertAlmostEqual(b.grad, (f(2, -3 + eps) - f(2, -3 - eps)) / (2 * eps), places=4)

    def test_gradiente_del_modelo_completo(self):
        """Compara los gradientes calculados con la derivada numérica."""
        m = modelo_pequeno()
        x = M.codificar("«hola»adios", m.stoi)
        y = M.codificar("hola»adios§", m.stoi)
        m.perdida_valor(list(x), list(y), 5).backward()
        eps = 1e-5
        for nombre in m.formas():
            fila = getattr(m, nombre)
            # el peso con más gradiente de cada matriz
            p = max((p for f in fila for p in f), key=lambda v: abs(v.grad))
            original = p.data
            p.data = original + eps
            mas = m.perdida_float(list(x), list(y), 5)
            p.data = original - eps
            menos = m.perdida_float(list(x), list(y), 5)
            p.data = original
            self.assertAlmostEqual(p.grad, (mas - menos) / (2 * eps), places=4, msg=nombre)


class TestModelo(unittest.TestCase):
    def test_rapido_y_con_gradientes_dan_lo_mismo(self):
        m = modelo_pequeno()
        ids = list(M.codificar("«hola»", m.stoi))
        con = m.forward(ids)
        sin = m.logits_float(ids)
        for fila_a, fila_b in zip(con, sin):
            for a, b in zip(fila_a, fila_b):
                self.assertAlmostEqual(a.data, b, places=9)

    def test_no_mira_el_futuro(self):
        m = modelo_pequeno()
        a = m.logits_float(list(M.codificar("hola", m.stoi)))
        b = m.logits_float(list(M.codificar("holo", m.stoi)))
        self.assertEqual(a[:3], b[:3])
        self.assertNotEqual(a[3], b[3])

    def test_guardar_y_cargar(self):
        m = modelo_pequeno()
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "p.json"
            m.guardar(ruta)
            n = M.MiniTransformer.cargar(ruta)
        self.assertEqual(n.vocab, m.vocab)
        ids = list(M.codificar("hola", m.stoi))
        for a, b in zip(m.logits_float(ids)[-1], n.logits_float(ids)[-1]):
            self.assertAlmostEqual(a, b, places=4)

    def test_rechaza_pesos_incoherentes(self):
        """El error real que tenía el repositorio: cabecera 64 con matrices de 16."""
        m = modelo_pequeno()
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "p.json"
            m.guardar(ruta)
            datos = json.loads(ruta.read_text(encoding="utf-8"))
            datos["d_model"] = 64
            ruta.write_text(json.dumps(datos), encoding="utf-8")
            with self.assertRaises(ValueError):
                M.MiniTransformer.cargar(ruta)

    def test_texto_demasiado_largo(self):
        m = modelo_pequeno(block_size=4)
        with self.assertRaises(ValueError):
            m.logits_float([0] * 5)
        with self.assertRaises(ValueError):
            iodes.tokenizar(m, "hola", "adios")

    def test_aprende_un_dialogo(self):
        m = modelo_pequeno(d_model=12)
        ejemplo = iodes.tokenizar(m, "hola", "adios")
        opt = M.Adam(m.parametros(), clip=1.0)
        primera = iodes.entrenar_lote(m, opt, [ejemplo], 0.02)
        for _ in range(60):
            ultima = iodes.entrenar_lote(m, opt, [ejemplo], 0.02)
        self.assertLess(ultima, primera / 5)
        self.assertEqual(M.generar(m, "hola", temperatura=0)[0], "adios")

    # Un modelo sin pre-entrenar necesita pasos más grandes que el real.
    @mock.patch.object(C, "CORR_LR", 0.02)
    @mock.patch.object(C, "CORR_MAX", 200)
    def test_corregir_no_borra_lo_anterior(self):
        m = modelo_pequeno(d_model=12)
        primera, _, _ = iodes.aprender_correccion(
            m, M.Adam(m.parametros(), clip=1.0), "hola", "adios", [])
        self.assertTrue(primera)
        segunda, conservados, antes = iodes.aprender_correccion(
            m, M.Adam(m.parametros(), clip=1.0), "adios", "hola", [("hola", "adios")])
        self.assertTrue(segunda)
        self.assertEqual((conservados, antes), (1, 1))


class TestDialogos(unittest.TestCase):
    def test_partir_linea(self):
        self.assertEqual(iodes.partir_linea("«hola»adiós§\n"), ("hola", "adiós"))
        self.assertIsNone(iodes.partir_linea("texto suelto"))
        self.assertIsNone(iodes.partir_linea("«sin fin»x"))

    def test_guardar_ejemplo_reemplaza_en_vez_de_duplicar(self):
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "chat.txt"
            ruta.write_text("«a»1§\n«b»2§", encoding="utf-8")  # sin salto final
            iodes.guardar_ejemplo(ruta, "a", "9")
            iodes.guardar_ejemplo(ruta, "c", "3")
            self.assertEqual(iodes.leer_chat(ruta), [("a", "9"), ("b", "2"), ("c", "3")])

    def test_limpiar(self):
        self.assertEqual(M.limpiar("  ho«la»§\n mundo "), "hola mundo")

    def test_buscar_archivo_ignora_mayusculas(self):
        self.assertTrue(C.buscar_archivo("datos.txt").exists())
        self.assertTrue(C.buscar_archivo("CHAT_PURO.TXT").exists())


@unittest.skipUnless((C.BASE / C.PESOS_CHAT).exists(), "todavía no hay pesos ajustados")
class TestPrograma(unittest.TestCase):
    def test_sin_comando_abre_el_chat(self):
        with mock.patch("builtins.input", return_value="salir"), \
             mock.patch("builtins.print") as imprimir:
            iodes.main([])
        salida = " ".join(str(a) for llamada in imprimir.call_args_list for a in llamada.args)
        self.assertIn("CHAT DE IODES", salida)


class TestPesosIncluidos(unittest.TestCase):
    def test_coinciden_con_la_configuracion(self):
        for nombre in (C.PESOS_BASE, C.PESOS_CHAT):
            m = M.MiniTransformer.cargar(C.BASE / nombre)
            self.assertEqual((m.d_model, m.block_size), (C.D_MODEL, C.BLOCK_SIZE), nombre)

    def test_responde_la_mayoria_de_los_dialogos(self):
        m = M.MiniTransformer.cargar(C.BASE / C.PESOS_CHAT)
        pares = iodes.leer_chat(C.buscar_archivo(C.CHAT))
        self.assertGreaterEqual(iodes.contar_aciertos(m, pares), 0.8 * len(pares))


if __name__ == "__main__":
    unittest.main()
