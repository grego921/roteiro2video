from roteiro2video.manifest import DONE, FAILED, PENDING, Manifest, hash_inputs


def test_mark_and_check_step(tmp_path):
    m = Manifest()
    h = hash_inputs("abc", 1, 2)
    assert not m.is_step_done("scenes", h)
    m.mark_step("scenes", h, DONE)
    assert m.is_step_done("scenes", h)
    # hash diferente (input mudou) => nao esta "done" para o novo input
    assert not m.is_step_done("scenes", hash_inputs("outro"))


def test_save_and_reload(tmp_path):
    path = tmp_path / "manifest.json"
    m = Manifest()
    h = hash_inputs("texto da cena 0")
    m.mark_scene_stage(0, "audio", h, DONE)
    m.mark_scene_stage(0, "image", h, FAILED, error="GPU sem memoria")
    m.save(path)

    reloaded = Manifest.load_or_create(path)
    assert reloaded.is_scene_stage_done(0, "audio", h)
    assert reloaded.scenes["0"]["image"].status == FAILED
    assert reloaded.scenes["0"]["image"].error == "GPU sem memoria"


def test_load_or_create_missing_file(tmp_path):
    m = Manifest.load_or_create(tmp_path / "nao-existe.json")
    assert m.steps == {}
    assert m.scenes == {}


def test_failed_scenes_listing():
    m = Manifest()
    h = hash_inputs("x")
    m.mark_scene_stage(0, "audio", h, DONE)
    m.mark_scene_stage(1, "audio", h, FAILED, error="boom")
    m.mark_scene_stage(2, "audio", h, PENDING)
    assert m.failed_scenes() == [1]


def test_kill_mid_run_and_resume_simulated(tmp_path):
    """Simula uma queda do runtime no meio da execucao: metade das cenas fica
    'done', metade nunca chega a ser marcada. Reconstruindo o Manifest a
    partir do arquivo salvo, so as cenas pendentes devem precisar ser
    refeitas."""
    path = tmp_path / "manifest.json"
    m = Manifest()
    for i in range(4):
        h = hash_inputs(f"cena {i}")
        if i < 2:
            m.mark_scene_stage(i, "audio", h, DONE)
        m.save(path)  # simula salvar apos cada cena processada

    # "queda": nunca processamos as cenas 2 e 3 -- o arquivo so tem 0 e 1.
    reloaded = Manifest.load_or_create(path)
    pending = [i for i in range(4) if str(i) not in reloaded.scenes]
    assert pending == [2, 3]
