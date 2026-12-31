//! A device lost at a submission: the step it carried is refused by name,
//! the shard is told once, and every later call answers by the same name.

use std::sync::{Arc, Mutex};

use super::outputs::bound;

/// What the device answers, asked whether it stands.
fn asked(engine: &mut impl engine::Completion) -> Result<Option<String>, String> {
    let (told, answer) = std::sync::mpsc::channel();
    let asking = engine.ask_device(Box::new(move |refused| told.send(refused).unwrap()));
    asking.map_err(|error| error.to_string())?;
    let within = std::time::Duration::from_secs(20);
    Ok(answer.recv_timeout(within).expect("it answers"))
}

#[test]
fn a_device_lost_at_a_submission_is_told_once_and_named_by_every_call() {
    let Some(mut bound) = bound("ended-lost") else {
        return;
    };
    let (instance, channels, _) = bound.bind(1);
    assert_eq!(bound.pass(instance, &channels, 5).0, bound.argmax(5));
    let told = Arc::new(Mutex::new(Vec::new()));
    let heard = Arc::clone(&told);
    let engine = &mut bound.loaded.engine;
    engine::Completion::on_device_fault(
        engine,
        Arc::new(move |why| heard.lock().unwrap().push(why)),
    );
    assert!(told.lock().unwrap().is_empty(), "it stands");
    assert_eq!(asked(engine), Ok(None), "it lands an empty frame");
    (engine.loaded().expect("loaded").device()).lose();
    for token in [9, 2, 3] {
        let lost = (bound.try_pass(instance, &channels, token)).expect_err("refused");
        assert!(lost.contains("DeviceLost: "), "by name: {lost}");
    }
    let refused = asked(&mut bound.loaded.engine);
    assert!(
        matches!(&refused, Err(why) | Ok(Some(why)) if why.contains("DeviceLost: ")),
        "{refused:?}"
    );
    let began = std::time::Instant::now();
    while told.lock().unwrap().is_empty() {
        assert!(began.elapsed().as_secs() < 5, "the shard is told");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let told = told.lock().unwrap();
    assert_eq!(told.len(), 1, "once: {told:?}");
    assert!(told[0].contains("DeviceLost: "), "{told:?}");
    let _ = std::fs::remove_dir_all(&bound.loaded.dir);
}

/// What a device says once its engine is going ends nothing: an orderly
/// stop stays one, though the driver gives the device up under it.
#[test]
fn a_device_lost_in_its_teardown_is_told_to_no_one() {
    let Some(mut bound) = bound("ended-teardown") else {
        return;
    };
    let told = Arc::new(Mutex::new(Vec::new()));
    let heard = Arc::clone(&told);
    let engine = &mut bound.loaded.engine;
    engine::Completion::on_device_fault(
        engine,
        Arc::new(move |why| heard.lock().unwrap().push(why)),
    );
    let ended = engine.loaded().expect("loaded").device().ended();
    let dir = bound.loaded.dir.clone();
    drop(bound);
    ended.tell("DeviceLost: the driver gave it up");
    assert!(told.lock().unwrap().is_empty(), "{told:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
