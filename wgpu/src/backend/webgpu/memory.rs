//! Frees GPU memory when the last handle to it is dropped.
//!
//! JavaScript only learns that a GPU object is unused when its garbage
//! collector runs, and the collector sees a tiny wrapper, not the memory behind
//! it. Left alone, dropped buffers and textures can fill a graphics card.
//! `destroy()` frees them at once, but makes any later use an error, including
//! uses wgpu allows because its handles are reference counted:
//!
//! - bind groups and render bundles share ownership of what they refer to;
//! - commands may use anything until they are submitted, so nothing is
//!   destroyed while a command encoder or an unsubmitted command buffer exists.
//!   Work that has been submitted is unaffected by `destroy()`.

use alloc::{rc::Rc, vec::Vec};
use core::cell::{Cell, RefCell};

use super::webgpu_sys;

#[derive(Debug)]
pub(super) enum Resource {
    Buffer(webgpu_sys::GpuBuffer),
    Texture(webgpu_sys::GpuTexture),
    QuerySet(webgpu_sys::GpuQuerySet),
}

impl Resource {
    fn destroy(&self) {
        match self {
            Self::Buffer(buffer) => buffer.destroy(),
            Self::Texture(texture) => texture.destroy(),
            Self::QuerySet(query_set) => query_set.destroy(),
        }
    }
}

/// Shared ownership of a resource, which is destroyed with its last owner.
#[derive(Debug)]
pub(super) struct Memory {
    /// Only `None` while being dropped.
    resource: Option<Resource>,
    reclaimer: Rc<Reclaimer>,
}

impl Memory {
    pub fn new(resource: Resource, reclaimer: &Rc<Reclaimer>) -> Rc<Self> {
        Rc::new(Self {
            resource: Some(resource),
            reclaimer: reclaimer.clone(),
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        let Some(resource) = self.resource.take() else {
            return;
        };
        if self.reclaimer.recordings.get() == 0 {
            resource.destroy();
        } else {
            self.reclaimer.unused.borrow_mut().push(resource);
        }
    }
}

/// Destroys the unused resources of one device.
#[derive(Debug, Default)]
pub(super) struct Reclaimer {
    /// How many sequences of commands have yet to be submitted or dropped.
    recordings: Cell<usize>,
    /// Resources without an owner that a recording may still use.
    unused: RefCell<Vec<Resource>>,
}

/// Commands that have not been submitted yet.
#[derive(Debug)]
pub(super) struct Recording(Rc<Reclaimer>);

impl Recording {
    pub fn new(reclaimer: &Rc<Reclaimer>) -> Rc<Self> {
        reclaimer.recordings.set(reclaimer.recordings.get() + 1);
        Rc::new(Self(reclaimer.clone()))
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let recordings = self.0.recordings.get() - 1;
        self.0.recordings.set(recordings);
        if recordings == 0 {
            for resource in self.0.unused.take() {
                resource.destroy();
            }
        }
    }
}
